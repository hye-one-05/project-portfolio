"""MediaPipe Gesture Recognizer의 해상도별 지연시간 기준선을 측정한다.

손 이미지가 없으면 빈 프레임으로 검출기 경로의 계산 기준선을 측정한다.
실제 손이 포함된 대표 이미지를 --image로 전달하면 더 현실적인 결과를 얻는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "models" / "gesture_recognizer.task"
PROFILES = {
    "ECO": (320, 180),
    "BALANCED": (480, 270),
    "ACCURATE": (640, 360),
}


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def model_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source(image_path):
    if image_path:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Image read failed: {image_path}")
        return frame, str(image_path.resolve()), True
    # 빈 프레임은 재현 가능한 계산 기준선이며 정확도나 실제 손 추적 성능을 의미하지 않는다.
    frame = np.full((540, 960, 3), 127, dtype=np.uint8)
    return frame, "synthetic_blank_frame", False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--output", type=Path, default=ROOT / "performance_baseline.json")
    args = parser.parse_args()
    if args.runs < 10:
        raise ValueError("--runs must be at least 10")
    if not args.model.exists():
        raise FileNotFoundError(args.model)
    source, source_name, contains_hand = load_source(args.image)

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    results = {}
    with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
        for name, (width, height) in PROFILES.items():
            resized = cv2.resize(source, (width, height))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            for _ in range(args.warmup):
                recognizer.recognize(image)
            latencies = []
            detected = 0
            for _ in range(args.runs):
                started = time.perf_counter()
                result = recognizer.recognize(image)
                latencies.append((time.perf_counter() - started) * 1000)
                detected += int(bool(result.hand_landmarks))
            p50 = percentile(latencies, 0.50)
            p95 = percentile(latencies, 0.95)
            results[name] = {
                "width": width, "height": height, "runs": args.runs,
                "mean_ms": statistics.fmean(latencies), "p50_ms": p50,
                "p95_ms": p95, "max_ms": max(latencies),
                "estimated_fps_from_p95": 1000.0 / max(p95, 1e-9),
                "hand_detection_rate": detected / args.runs,
            }

    # 24 FPS의 프레임 시간 중 80%만 추론에 사용해 표시·상태기계·RC 여유를 남긴다.
    inference_budget_ms = (1000.0 / 24.0) * 0.80
    if results["ACCURATE"]["p95_ms"] <= inference_budget_ms:
        recommended = "ACCURATE"
    elif results["BALANCED"]["p95_ms"] <= inference_budget_ms:
        recommended = "BALANCED"
    else:
        recommended = "BALANCED_WITH_LATENCY_WARNING"
    output = {
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "mediapipe": mp.__version__,
            "opencv": cv2.__version__,
        },
        "model": {"path": str(args.model.resolve()), "sha256": model_hash(args.model)},
        "source": {"name": source_name, "contains_hand": contains_hand},
        "target_fps": 24.0,
        "inference_budget_ms": inference_budget_ms,
        "profiles": results,
        "recommended_start_profile": recommended,
        "warning": None if contains_hand else "빈 프레임 기준선입니다. 실제 손 이미지로 다시 측정해야 최종 결정할 수 있습니다.",
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: {"p50_ms": round(value["p50_ms"], 2), "p95_ms": round(value["p95_ms"], 2)} for name, value in results.items()}, ensure_ascii=False, indent=2))
    print("Recommended:", recommended)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
