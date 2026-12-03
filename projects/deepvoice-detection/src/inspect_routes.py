"""Inspect component routing using a small, synthetic set of presence scores."""

import argparse
import csv
import math
from pathlib import Path


def choose_component_route(voice_present, music_present):
    # Conservative thresholds fixed before examining held-out routing outcomes.
    if voice_present >= 0.95 and music_present <= 0.05:
        return "voice_only"
    if music_present >= 0.95 and voice_present <= 0.05:
        return "music_only"
    return "separate"


def probability(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"Expected a probability between 0 and 1, got {value!r}")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "examples" / "component_scores.csv"
    parser.add_argument("--input", type=Path, default=default)
    parser.add_argument("--check", action="store_true", help="verify the expected route")
    args = parser.parse_args()
    failed = False
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            route = choose_component_route(
                probability(row["voice_present"]), probability(row["music_present"])
            )
            source = row["synthetic_components"]
            if source not in {"voice", "music", "both"}:
                raise ValueError(f"Unknown component label {source!r}")
            skipped = (
                (route == "voice_only" and source != "voice")
                or (route == "music_only" and source != "music")
            )
            note = "실제 포함된 성분을 건너뜀" if skipped else "포함된 성분 처리"
            print(f"{row['case']} | {source} | {route} | {note}")
            if args.check and route != row["expected_route"]:
                failed = True
                print(f"  expected {row['expected_route']}, received {route}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
