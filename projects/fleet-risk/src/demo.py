"""Aggregate synthetic event counts using the distance travelled as exposure."""
import csv
from collections import defaultdict
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fleet_groups.csv"


def stratify(rows, dimensions):
    totals = defaultdict(lambda: [0, 0])
    for row in rows:
        distance, events = int(row["vehicle_km"]), int(row["events"])
        if distance <= 0 or events < 0:
            raise ValueError("Expected positive distance and nonnegative event count")
        group = tuple(row[column] for column in dimensions)
        totals[group][0] += distance
        totals[group][1] += events
    return totals


def main():
    with EXAMPLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for dimensions in [("fleet_type",), ("fleet_type", "experience_band")]:
        print("Group by " + " / ".join(dimensions))
        for group, (distance, events) in sorted(stratify(rows, dimensions).items()):
            rate = events * 1000 / distance
            print(f"  {' / '.join(group)} | {events} events / {distance} km | {rate:.2f} per 1000 km")


if __name__ == "__main__":
    main()
