"""학습된 .task 모델을 테스트 이미지에 실행하고 예측·지연시간 CSV를 만든다."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import mediapipe as mp


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "exported_model" / "gesture_recognizer.task")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "prepared" / "test")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions.csv")
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--runtime-config", type=Path)
    args = parser.parse_args()
    if not args.model.exists():
        raise FileNotFoundError(args.model)
    if not args.data.exists():
        raise FileNotFoundError(args.data)
    class_thresholds = {}
    if args.runtime_config:
        runtime = json.loads(args.runtime_config.read_text(encoding="utf-8"))
        class_thresholds = runtime.get("class_thresholds", {})

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.50,
    )
    rows = []
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
        for label_dir in sorted(path for path in args.data.iterdir() if path.is_dir()):
            for image_path in sorted(path for path in label_dir.iterdir() if path.suffix.lower() in suffixes):
                image = mp.Image.create_from_file(str(image_path))
                started = time.perf_counter()
                result = recognizer.recognize(image)
                latency_ms = (time.perf_counter() - started) * 1000
                predicted, score, runner_up_score = "none", 0.0, 0.0
                if result.gestures and result.gestures[0]:
                    category = result.gestures[0][0]
                    score = float(category.score)
                    if len(result.gestures[0]) > 1:
                        runner_up_score = float(result.gestures[0][1].score)
                    required_score = max(args.score_threshold, float(class_thresholds.get(category.category_name, 0.0)))
                    if score >= required_score:
                        predicted = category.category_name
                rows.append({
                    "file": str(image_path), "actual": label_dir.name,
                    "predicted": predicted, "score": f"{score:.6f}",
                    "runner_up_score": f"{runner_up_score:.6f}",
                    "score_margin": f"{score-runner_up_score:.6f}",
                    "latency_ms": f"{latency_ms:.3f}",
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("file", "actual", "predicted", "score", "runner_up_score", "score_margin", "latency_ms"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
