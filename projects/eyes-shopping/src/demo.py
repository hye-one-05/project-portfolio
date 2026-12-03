"""Explore how an item's orientation, name and quantity affect a shopping prompt."""

import argparse
import json
from pathlib import Path


def sideways_text(reading):
    """Original EYES area-weighted orientation rule, formatted for readability."""
    vertical = total = 0
    for line in reading.get("lines", []):
        points = line.get("polygon", [])
        if (
            line.get("confidence", 0) < 0.45
            or len(points) != 4
            or len(line.get("text", "").strip()) < 2
        ):
            continue
        xs, ys = zip(*points)
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if max(w, h) < 40:
            continue
        area = w * h
        total += area
        if h > 1.3 * max(w, 1):
            vertical += area
    return bool(total and vertical / total > 0.65)


def product_guidance(reading, catalog):
    if sideways_text(reading):
        return "rotate", "상품을 돌려 글자가 가로로 보이게 해 주세요."

    # These synthetic examples represent the product name and quantity as separate lines.
    labels = {
        line["text"].casefold().replace(" ", "")
        for line in reading["lines"]
        if line["confidence"] >= 0.90
    }
    named = [item for item in catalog if item["name"].casefold().replace(" ", "") in labels]
    if not named:
        return "check", "상품 이름을 확인하기 어렵습니다. 앞면을 다시 보여 주세요."
    if not any(any(char.isdigit() for char in label) for label in labels):
        return "quantity", "같은 이름의 상품이 있을 수 있어요. 용량 표시를 보여 주세요."
    matched = [item for item in named if item["quantity"].casefold().replace(" ", "") in labels]
    if len(matched) != 1:
        return "check", "이름과 용량으로 상품 하나를 확인할 수 없습니다."
    item = matched[0]
    return "identified", f"{item['name']} {item['quantity']}를 확인했습니다."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "examples" / "readings.json"
    parser.add_argument("--input", type=Path, default=default)
    parser.add_argument("--check", action="store_true", help="compare with each expected status")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    failed = False
    for case in data["cases"]:
        status, message = product_guidance(case, data["catalog"])
        print(f"{case['case']} [{status}] {message}")
        if args.check and status != case["expected"]:
            failed = True
            print(f"  expected {case['expected']}, received {status}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
