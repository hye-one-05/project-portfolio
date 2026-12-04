"""개인 보정 CSV에서 깊이 이동과 손바닥 수평 임계값을 계산한다."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position); high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def rolling_velocities(rows, window=0.80, minimum_span=0.35):
    histories = defaultdict(deque)
    velocities = defaultdict(list)
    for row in sorted(rows, key=lambda item: float(item["timestamp"])):
        if str(row["hand_present"]) not in ("1", "True", "true"):
            continue
        phase = row["phase"]
        now, scale = float(row["timestamp"]), float(row["hand_scale"])
        if scale <= 0:
            continue
        history = histories[phase]
        history.append((now, math.log(scale)))
        while history and now - history[0][0] > window:
            history.popleft()
        if len(history) < 5 or now - history[0][0] < minimum_span:
            continue
        times = [item[0] - history[0][0] for item in history]
        values = [item[1] for item in history]
        mean_t, mean_v = sum(times)/len(times), sum(values)/len(values)
        denominator = sum((value-mean_t)**2 for value in times)
        if denominator > 1e-12:
            velocities[phase].append(sum((t-mean_t)*(v-mean_v) for t,v in zip(times,values))/denominator)
    return velocities


def tune_parameters(rows):
    velocities = rolling_velocities(rows)
    stationary = [abs(value) for value in velocities["stationary_open_palm"]]
    forward = [value for value in velocities["forward_push"] if value > 0]
    backward = [-value for value in velocities["backward_pull"] if value < 0]
    enough_motion = min(len(stationary), len(forward), len(backward)) >= 10
    if enough_motion:
        noise = percentile(stationary, 0.95)
        movement_floor = min(percentile(forward, 0.25), percentile(backward, 0.25))
        separation = movement_floor > noise * 1.5
        enter = max(noise * 1.8, (noise + movement_floor) / 2)
        release = max(noise * 1.2, enter * 0.45)
    else:
        noise, movement_floor, separation, enter, release = None, None, False, 0.13, 0.06

    horizontal = [float(row["horizontal_score"]) for row in rows if row["phase"] == "hover_horizontal" and str(row["hand_present"]) in ("1","True","true")]
    vertical = [float(row["horizontal_score"]) for row in rows if row["phase"] == "vertical_open_palm" and str(row["hand_present"]) in ("1","True","true")]
    best = None
    for step in range(30, 96):
        threshold = step / 100
        hover_recall = sum(value >= threshold for value in horizontal) / max(len(horizontal), 1)
        false_positive = sum(value >= threshold for value in vertical) / max(len(vertical), 1)
        score = hover_recall - false_positive
        candidate = (score, hover_recall, -false_positive, threshold)
        if best is None or candidate > best:
            best = candidate
    horizontal_threshold = best[3] if best else 0.72
    horizontal_gate = len(horizontal) >= 20 and len(vertical) >= 20 and best[1] >= 0.90 and -best[2] <= 0.10
    return {
        "depth_enter_threshold": enter,
        "depth_release_threshold": release,
        "horizontal_threshold": horizontal_threshold,
        "motion_gate_passed": enough_motion and separation,
        "horizontal_gate_passed": horizontal_gate,
        "details": {
            "stationary_velocity_count": len(stationary), "forward_velocity_count": len(forward), "backward_velocity_count": len(backward),
            "stationary_noise_p95": noise, "movement_floor_p25": movement_floor,
            "horizontal_count": len(horizontal), "vertical_count": len(vertical),
            "hover_recall": best[1] if best else 0.0, "vertical_false_positive": -best[2] if best else 1.0,
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "motion_calibration.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "motion_calibration_report.json")
    parser.add_argument("--runtime-config", type=Path, default=ROOT / "runtime_config.json")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result = tune_parameters(rows)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    gates_passed = result["motion_gate_passed"] and result["horizontal_gate_passed"]
    if args.apply:
        if not gates_passed:
            raise RuntimeError("Calibration gates failed; runtime_config was not changed")
        runtime = json.loads(args.runtime_config.read_text(encoding="utf-8"))
        runtime.setdefault("temporal", {}).update({
            "depth_enter_threshold": result["depth_enter_threshold"],
            "depth_release_threshold": result["depth_release_threshold"],
            "horizontal_threshold": result["horizontal_threshold"],
        })
        runtime["motion_calibration"] = {"source": str(args.input), "gates_passed": True, "details": result["details"]}
        args.runtime_config.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Applied:", args.apply and gates_passed)


if __name__ == "__main__":
    main()
