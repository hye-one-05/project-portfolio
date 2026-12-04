"""Evaluate end-to-end command stability and response latency from a labeled CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMANDS = (
    "START", "LAND", "HOVER", "UP", "DOWN", "LEFT", "RIGHT",
    "FORWARD", "BACKWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "NONE",
)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def evaluate(rows):
    normalized = []
    for row in rows:
        expected = row["expected_command"].strip().upper()
        predicted = row["predicted_command"].strip().upper()
        if expected not in COMMANDS or predicted not in COMMANDS:
            raise ValueError(f"unknown command: expected={expected}, predicted={predicted}")
        normalized.append((float(row["timestamp"]), expected, predicted))
    normalized.sort()
    confusion = Counter((expected, predicted) for _, expected, predicted in normalized)
    per_command = {}
    operational_f1_values = []
    for command in COMMANDS[:-1]:
        tp = confusion[(command, command)]
        fp = sum(confusion[(other, command)] for other in COMMANDS if other != command)
        fn = sum(confusion[(command, other)] for other in COMMANDS if other != command)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_command[command] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        if tp + fn and command not in ("START", "LAND"):
            operational_f1_values.append(f1)

    latencies = defaultdict(list)
    index = 0
    while index < len(normalized):
        segment_start = index
        expected = normalized[index][1]
        while index + 1 < len(normalized) and normalized[index + 1][1] == expected:
            index += 1
        if expected != "NONE":
            start_time = normalized[segment_start][0]
            for match_index in range(segment_start, index + 1):
                if normalized[match_index][2] == expected:
                    latencies[expected].append(normalized[match_index][0] - start_time)
                    break
        index += 1

    duration = normalized[-1][0] - normalized[0][0] if len(normalized) > 1 else 0.0
    false_critical = sum(
        count for (expected, predicted), count in confusion.items()
        if expected != predicted and predicted in ("START", "LAND")
    )
    false_critical_per_minute = false_critical / (duration / 60) if duration > 0 else float(false_critical)
    latency_values = [value for command, values in latencies.items() if command not in ("START", "LAND") for value in values]
    critical_latencies = [value for command in ("START", "LAND") for value in latencies[command]]
    macro_f1 = sum(operational_f1_values) / len(operational_f1_values) if operational_f1_values else 0.0
    start_precision = per_command["START"]["precision"]
    land_precision = per_command["LAND"]["precision"]
    response_p95 = percentile(latency_values, 0.95)
    critical_hold_valid = (
        len(critical_latencies) >= 2
        and all(1.80 <= value <= 2.50 for value in critical_latencies)
    )
    approved = (
        start_precision >= 0.98 and land_precision >= 0.98
        and macro_f1 >= 0.90 and false_critical == 0
        and response_p95 is not None and response_p95 <= 0.50
        and critical_hold_valid
    )
    return {
        "sample_count": len(normalized),
        "duration_seconds": duration,
        "macro_f1": macro_f1,
        "false_start_land_count": false_critical,
        "false_start_land_per_minute": false_critical_per_minute,
        "response_latency_p95_seconds": response_p95,
        "start_land_hold_latencies_seconds": critical_latencies,
        "start_land_hold_valid": critical_hold_valid,
        "per_command": per_command,
        "approved_for_simulation_integration": approved,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "command_timeline.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "command_timeline_report.json")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        result = evaluate(csv.DictReader(stream))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
