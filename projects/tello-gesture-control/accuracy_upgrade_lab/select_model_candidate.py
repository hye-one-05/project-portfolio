"""Select a model using validation reports only; the untouched test split stays sealed."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SAFETY = ("open_palm", "closed_fist")
DIRECTIONS = ("point_up", "point_down", "point_left", "point_right", "thumb_left", "thumb_right")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_metrics(report):
    classes = report.get("classification_report", {})
    safety_precision = min(classes.get(label, {}).get("precision", 0.0) for label in SAFETY)
    direction_f1 = sum(classes.get(label, {}).get("f1-score", 0.0) for label in DIRECTIONS) / len(DIRECTIONS)
    none_recall = classes.get("none", {}).get("recall", 0.0)
    latency_p95 = float(report.get("latency_ms", {}).get("p95", float("inf")))
    gates = {
        "safety_precision": safety_precision >= 0.98,
        "direction_f1": direction_f1 >= 0.90,
        "none_recall": none_recall >= 0.90,
        "latency": latency_p95 <= 1000 / 24,
    }
    return {
        "safety_precision_min": safety_precision,
        "direction_macro_f1": direction_f1,
        "none_recall": none_recall,
        "latency_p95_ms": latency_p95,
        "gates": gates,
        "eligible": all(gates.values()),
    }


def select(candidates):
    eligible = [candidate for candidate in candidates if candidate["metrics"]["eligible"]]
    if not eligible:
        return None
    return max(eligible, key=lambda item: (
        item["metrics"]["safety_precision_min"],
        item["metrics"]["direction_macro_f1"],
        item["metrics"]["none_recall"],
        -item["metrics"]["latency_p95_ms"],
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments")
    parser.add_argument("--output", type=Path, default=ROOT / "model_selection_report.json")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--destination", type=Path, default=ROOT / "exported_model" / "gesture_recognizer.task")
    args = parser.parse_args()
    candidates = []
    for directory in sorted(path for path in args.experiments.glob("*") if path.is_dir()):
        model = directory / "gesture_recognizer.task"
        report_path = directory / "validation_report.json"
        if model.exists() and report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            candidates.append({
                "name": directory.name,
                "model": str(model),
                "model_sha256": sha256(model),
                "metrics": candidate_metrics(report),
            })
    selected = select(candidates)
    output = {
        "selection_split": "validation",
        "candidate_count": len(candidates),
        "candidates": candidates,
        "selected": selected,
        "promoted": False,
        "test_split_used_for_selection": False,
    }
    if args.promote:
        if selected is None:
            raise RuntimeError("No candidate passed every validation gate; nothing was promoted")
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected["model"], args.destination)
        output["promoted"] = True
        output["destination"] = str(args.destination)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected["name"] if selected else None, "promoted": output["promoted"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
