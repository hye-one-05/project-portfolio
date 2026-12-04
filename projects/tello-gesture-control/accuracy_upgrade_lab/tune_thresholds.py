"""Validation 예측에서 클래스별 score threshold를 자동 선택한다.

START/LAND에 대응하는 open_palm/closed_fist는 precision을 먼저 보장하고,
나머지는 F1을 최대화한다. Test split에는 절대 사용하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SAFETY_CLASSES = {"open_palm", "closed_fist"}


def binary_metrics(rows, label, threshold):
    true_positive = false_positive = false_negative = 0
    for row in rows:
        actual_positive = row["actual"] == label
        predicted_positive = row["predicted"] == label and float(row["score"]) >= threshold
        if actual_positive and predicted_positive:
            true_positive += 1
        elif not actual_positive and predicted_positive:
            false_positive += 1
        elif actual_positive and not predicted_positive:
            false_negative += 1
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": true_positive, "fp": false_positive, "fn": false_negative}


def choose_threshold(rows, label, safety_precision=0.98):
    candidates = [round(value / 100, 2) for value in range(35, 100)]
    results = [(threshold, binary_metrics(rows, label, threshold)) for threshold in candidates]
    if label in SAFETY_CLASSES:
        eligible = [item for item in results if item[1]["precision"] >= safety_precision and item[1]["tp"] > 0]
        if eligible:
            # 안전 precision을 만족하는 후보 중 recall, F1, 낮은 threshold 순으로 선택한다.
            return max(eligible, key=lambda item: (item[1]["recall"], item[1]["f1"], -item[0])), True
        # 충족 후보가 없으면 가장 보수적인 임계값을 사용하고 gate 실패로 기록한다.
        return max(results, key=lambda item: (item[1]["precision"], item[0])), False
    return max(results, key=lambda item: (item[1]["f1"], item[1]["precision"], item[1]["recall"], -item[0])), True


def tune(rows, safety_precision=0.98):
    labels = sorted(set(row["actual"] for row in rows) | set(row["predicted"] for row in rows))
    labels = [label for label in labels if label]
    thresholds, details, gates = {}, {}, {}
    for label in labels:
        if label == "none":
            thresholds[label] = 0.0
            details[label] = binary_metrics(rows, label, 0.0)
            gates[label] = True
            continue
        (threshold, metrics), gate = choose_threshold(rows, label, safety_precision)
        thresholds[label] = threshold
        details[label] = {"threshold": threshold, **metrics}
        gates[label] = gate
    return thresholds, details, gates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=ROOT / "validation_predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime_config.json")
    parser.add_argument("--safety-precision", type=float, default=0.98)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("Validation prediction CSV is empty")
    thresholds, details, gates = tune(rows, args.safety_precision)
    config = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    config["class_thresholds"] = thresholds
    config.setdefault("temporal", {}).update({
            "vote_window": 7,
            "required_votes": 5,
            "min_class_margin": 0.10,
            "hold_seconds": 2.0,
            "max_result_age_ms": 200.0,
            "depth_enter_threshold": 0.13,
            "depth_release_threshold": 0.06
        })
    config["tuning"] = {
            "source": str(args.predictions),
            "safety_precision_target": args.safety_precision,
            "details": details,
            "gates": gates,
            "safety_gate_passed": all(gates.get(label, False) for label in SAFETY_CLASSES)
    }
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(thresholds, ensure_ascii=False, indent=2))
    print("Safety threshold gate:", config["tuning"]["safety_gate_passed"])


if __name__ == "__main__":
    main()
