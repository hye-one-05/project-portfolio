"""Merge contiguous above-threshold segments in an artificial score trace."""
import argparse
import csv
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "segments.csv"


def alert_intervals(rows, threshold):
    intervals = []
    previous_end = None
    for row in rows:
        start, end, score = float(row["start_s"]), float(row["end_s"]), float(row["score"])
        if not (0 <= start < end and 0 <= score <= 1):
            raise ValueError("Invalid segment boundary or score")
        if previous_end is not None and start < previous_end:
            raise ValueError("Segments must be ordered and non-overlapping")
        if score >= threshold:
            if intervals and intervals[-1][1] == start:
                previous_start, _, peak = intervals[-1]
                intervals[-1] = (previous_start, end, max(peak, score))
            else:
                intervals.append((start, end, score))
        previous_end = end
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--input", type=Path, default=EXAMPLE)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    with args.input.open(encoding="utf-8", newline="") as stream:
        intervals = alert_intervals(csv.DictReader(stream), args.threshold)
    print(f"Alert intervals: {len(intervals)}")
    for start, end, peak in intervals:
        print(f"[{start:g}, {end:g}) seconds | peak {peak:.2f}")


if __name__ == "__main__":
    main()
