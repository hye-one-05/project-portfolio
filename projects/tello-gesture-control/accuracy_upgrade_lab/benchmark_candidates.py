"""Run the same validation-only threshold and performance pipeline for every model candidate."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command):
    print("RUN:", " ".join(map(str, command)))
    subprocess.run(command, check=True, cwd=str(ROOT.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments")
    parser.add_argument("--validation", type=Path, default=ROOT / "dataset" / "prepared" / "validation")
    args = parser.parse_args()
    candidates = sorted(path for path in args.experiments.glob("*") if (path / "gesture_recognizer.task").exists())
    if not candidates:
        raise RuntimeError("No exported candidate gesture_recognizer.task files found")
    for directory in candidates:
        model = directory / "gesture_recognizer.task"
        raw = directory / "validation_predictions_raw.csv"
        runtime = directory / "runtime_config.json"
        filtered = directory / "validation_predictions.csv"
        report = directory / "validation_report.json"
        run([sys.executable, str(ROOT / "benchmark_model.py"), "--model", str(model), "--data", str(args.validation), "--output", str(raw), "--score-threshold", "0"])
        run([sys.executable, str(ROOT / "tune_thresholds.py"), "--predictions", str(raw), "--output", str(runtime)])
        run([sys.executable, str(ROOT / "benchmark_model.py"), "--model", str(model), "--data", str(args.validation), "--output", str(filtered), "--runtime-config", str(runtime)])
        run([sys.executable, str(ROOT / "evaluate_predictions.py"), "--predictions", str(filtered), "--output", str(report)])
    print(f"Benchmarked {len(candidates)} candidates on validation only")


if __name__ == "__main__":
    main()
