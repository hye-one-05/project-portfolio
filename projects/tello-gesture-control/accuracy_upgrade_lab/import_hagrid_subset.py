"""Import a small HaGRID subset as train-only auxiliary data.

Expected extracted folders: palm/, fist/, no_gesture/. Public data is never
used as validation or test evidence for this Tello project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MAPPING = {"palm": "open_palm", "fist": "closed_fist", "no_gesture": "none"}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def deterministic_sample(paths, count, seed):
    ordered = sorted(paths, key=lambda path: hashlib.sha256(f"{seed}:{path.name}".encode()).digest())
    return ordered[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Extracted HaGRID dataset root")
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=260807)
    parser.add_argument("--session", default="public_hagrid_aux")
    args = parser.parse_args()
    if args.per_class <= 0:
        raise ValueError("--per-class must be positive")
    destination = ROOT / "dataset" / "sessions" / args.session
    staging = destination.with_name(destination.name + "_next")
    if staging.exists():
        shutil.rmtree(staging)
    labels = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["labels"].values()
    for label in labels:
        (staging / label).mkdir(parents=True, exist_ok=True)

    counts = {}
    provenance = []
    for source_label, target_label in MAPPING.items():
        source_dir = args.source / source_label
        if not source_dir.exists():
            raise FileNotFoundError(f"Missing HaGRID class folder: {source_dir}")
        candidates = [path for path in source_dir.rglob("*") if path.suffix.lower() in SUFFIXES]
        selected = deterministic_sample(candidates, args.per_class, args.seed)
        if not selected:
            raise RuntimeError(f"No images found in {source_dir}")
        for index, source_path in enumerate(selected):
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            target = staging / target_label / f"hagrid_{source_label}_{index:06d}{source_path.suffix.lower()}"
            shutil.copy2(source_path, target)
            final_target = destination / target_label / target.name
            provenance.append({"source": str(source_path), "target": str(final_target.relative_to(ROOT)), "sha256": digest})
        counts[target_label] = len(selected)

    summary = {
        "session": args.session,
        "source": "public_auxiliary",
        "dataset": "HaGRIDv2",
        "upstream": "https://github.com/hukenovs/hagrid",
        "license": "CC BY-SA 4.0 variant; review upstream license before redistribution",
        "class_mapping": MAPPING,
        "counts": counts,
        "created_at": datetime.now().isoformat(),
        "train_only": True,
    }
    (staging / "session_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (staging / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
