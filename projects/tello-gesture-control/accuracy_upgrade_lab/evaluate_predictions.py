"""예측 CSV에서 클래스별 지표와 비행 통합 승인 여부를 계산한다."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAFETY_CLASSES = ("open_palm", "closed_fist")
DIRECTION_CLASSES = (
    "point_up", "point_down", "point_left", "point_right", "thumb_left", "thumb_right"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation_report.json")
    args = parser.parse_args()
    try:
        import numpy as np
        from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score
    except ImportError as error:
        raise RuntimeError(
            "평가 패키지가 없습니다. pip install numpy scikit-learn 을 실행하세요."
        ) from error
    with args.predictions.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("Prediction CSV is empty")

    actual = [row["actual"] for row in rows]
    predicted = [row["predicted"] for row in rows]
    latencies = np.array([float(row["latency_ms"]) for row in rows])
    labels = sorted(set(actual) | set(predicted))
    report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=labels).tolist()

    safety_precision = {
        label: precision_score(actual, predicted, labels=[label], average="micro", zero_division=0)
        for label in SAFETY_CLASSES
    }
    none_recall = recall_score(actual, predicted, labels=["none"], average="micro", zero_division=0)
    direction_f1 = float(np.mean([report.get(label, {}).get("f1-score", 0.0) for label in DIRECTION_CLASSES]))
    p95_latency = float(np.percentile(latencies, 95))
    estimated_fps = 1000.0 / max(p95_latency, 1e-6)
    gates = {
        "open_palm_precision_0.98": safety_precision["open_palm"] >= 0.98,
        "closed_fist_precision_0.98": safety_precision["closed_fist"] >= 0.98,
        "direction_macro_f1_0.90": direction_f1 >= 0.90,
        "none_recall_0.90": none_recall >= 0.90,
        "p95_estimated_fps_24": estimated_fps >= 24.0,
    }
    output = {
        "sample_count": len(rows), "labels": labels,
        "classification_report": report, "confusion_matrix": matrix,
        "latency_ms": {"mean": float(latencies.mean()), "p95": p95_latency, "max": float(latencies.max())},
        "estimated_fps_from_p95": estimated_fps,
        "gates": gates, "approved_for_simulation_integration": all(gates.values()),
        "approved_for_real_flight": False,
        "note": "실제 비행 승인은 시뮬레이션·RC 회귀·저고도 안전 시험 후 별도 결정",
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["gates"], ensure_ascii=False, indent=2))
    print("Simulation integration:", output["approved_for_simulation_integration"])
    print("Real flight: False (requires hardware safety validation)")


if __name__ == "__main__":
    main()
