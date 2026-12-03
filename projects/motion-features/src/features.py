"""Summarize a synthetic three-axis signal by segment."""
import csv
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean


def summarize(rows):
    by_segment = {}
    for row in rows:
        magnitude = hypot(*(float(row[axis]) for axis in ("x", "y", "z")))
        by_segment.setdefault(row["segment"], []).append(magnitude)
    for name, values in by_segment.items():
        squares = [value ** 2 for value in values]
        yield name, fmean(values), sqrt(fmean(squares)), sqrt(sum(squares))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "examples" / "motion.csv"
    with path.open(encoding="utf-8", newline="") as file:
        print("구간,평균 크기,RMS,RSS")
        for name, mean, rms, rss in summarize(csv.DictReader(file)):
            print(f"{name},{mean:.2f},{rms:.2f},{rss:.2f}")
