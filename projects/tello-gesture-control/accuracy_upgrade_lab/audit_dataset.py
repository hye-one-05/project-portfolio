"""학습 전 데이터 수량·품질·중복·split 누수를 검사한다."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference_hash(gray):
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    differences = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in differences.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def inspect_image(path):
    image = cv2.imread(str(path))
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "width": int(image.shape[1]), "height": int(image.shape[0]),
        "brightness": float(gray.mean()),
        "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "sha256": file_sha256(path), "dhash": difference_hash(gray),
    }


def audit(root=ROOT, config=None):
    root = Path(root)
    if config is None:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    labels = tuple(config["labels"].values())
    sessions_root = root / "dataset" / "sessions"
    sessions = sorted(path for path in sessions_root.glob("*") if path.is_dir())
    counts = Counter()
    session_coverage = defaultdict(set)
    corrupted = []
    brightness, blur_scores = [], []
    exact_groups, perceptual_groups = defaultdict(list), defaultdict(list)

    for session in sessions:
        for label in labels:
            images = [path for path in (session / label).glob("*") if path.suffix.lower() in IMAGE_SUFFIXES]
            if images:
                session_coverage[label].add(session.name)
            for image_path in images:
                metrics = inspect_image(image_path)
                if metrics is None:
                    corrupted.append(str(image_path.relative_to(root)))
                    continue
                counts[label] += 1
                brightness.append(metrics["brightness"])
                blur_scores.append(metrics["blur_score"])
                item = {"file": str(image_path.relative_to(root)), "label": label, "session": session.name}
                exact_groups[metrics["sha256"]].append(item)
                perceptual_groups[metrics["dhash"]].append(item)

    exact_cross_label = [items for items in exact_groups.values() if len(items) > 1 and len({item["label"] for item in items}) > 1]
    near_duplicate_groups = [items for items in perceptual_groups.values() if len(items) >= 5]
    non_none_counts = [counts[label] for label in labels if label != "none"]
    non_none_mean = sum(non_none_counts) / max(len(non_none_counts), 1)
    none_ratio = counts["none"] / max(non_none_mean, 1)

    prepared_root = root / "dataset" / "prepared"
    split_counts = {}
    prepared_hashes = defaultdict(list)
    for split in ("train", "validation", "test"):
        split_counts[split] = {}
        for label in labels:
            images = [p for p in (prepared_root / split / label).glob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
            split_counts[split][label] = len(images)
            for image in images:
                prepared_hashes[file_sha256(image)].append({"split": split, "label": label, "file": str(image.relative_to(root))})
    cross_split_duplicates = [items for items in prepared_hashes.values() if len({item["split"] for item in items}) > 1]
    split_complete = all(split_counts[split][label] > 0 for split in split_counts for label in labels)
    brightness_p05 = percentile(brightness, 0.05)
    brightness_p95 = percentile(brightness, 0.95)
    blur_p05 = percentile(blur_scores, 0.05)
    gates = {
        "minimum_sessions": len(sessions) >= config["minimum_sessions"],
        "minimum_images_each_class": all(counts[label] >= config["minimum_images_per_class"] for label in labels),
        "none_ratio": none_ratio >= config["minimum_none_ratio"],
        "no_corrupted_images": not corrupted,
        "no_exact_cross_label_duplicates": not exact_cross_label,
        "no_cross_split_duplicates": not cross_split_duplicates,
        "all_splits_contain_all_labels": split_complete,
        "minimum_session_coverage_each_label": all(len(session_coverage[label]) >= config["minimum_sessions"] for label in labels),
        "brightness_range": brightness_p05 is not None and brightness_p05 >= config.get("minimum_brightness", 0.0) and brightness_p95 <= config.get("maximum_brightness", 255.0),
        "blur_quality": blur_p05 is not None and blur_p05 >= config.get("minimum_blur_score", 0.0),
    }
    return {
        "session_count": len(sessions),
        "sessions": [session.name for session in sessions],
        "counts": {label: counts[label] for label in labels},
        "sessions_per_label": {label: sorted(session_coverage[label]) for label in labels},
        "none_ratio_vs_other_mean": none_ratio,
        "quality": {
            "brightness_p05": brightness_p05,
            "brightness_p95": brightness_p95,
            "blur_p05": blur_p05,
        },
        "corrupted_images": corrupted,
        "exact_cross_label_duplicates": exact_cross_label,
        "cross_split_duplicates": cross_split_duplicates,
        "large_perceptual_duplicate_groups": near_duplicate_groups[:50],
        "prepared_split_counts": split_counts,
        "gates": gates,
        "ready_for_training": all(gates.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset_audit.json")
    args = parser.parse_args()
    report = audit(args.root)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["gates"], ensure_ascii=False, indent=2))
    print("Ready for training:", report["ready_for_training"])
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
