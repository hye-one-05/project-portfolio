"""촬영 세션 전체를 한 split에 배정해 데이터 누수를 방지한다."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
SESSIONS = ROOT / "dataset" / "sessions"
PREPARED = ROOT / "dataset" / "prepared"


def split_for_session(name):
    digest = hashlib.sha256(f"{CONFIG['random_seed']}:{name}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    train = CONFIG["split_ratios"]["train"]
    validation = train + CONFIG["split_ratios"]["validation"]
    if value < train:
        return "train"
    if value < validation:
        return "validation"
    return "test"


def assign_sessions(names):
    """Deterministically allocate whole sessions while keeping every split non-empty."""
    names = list(names)
    if len(names) < 3:
        raise ValueError("at least three sessions are required")
    ordered = sorted(
        names,
        key=lambda name: hashlib.sha256(f"{CONFIG['random_seed']}:{name}".encode()).digest(),
    )
    count = len(ordered)
    validation_count = max(1, round(count * CONFIG["split_ratios"]["validation"]))
    test_count = max(1, round(count * CONFIG["split_ratios"]["test"]))
    if validation_count + test_count >= count:
        validation_count = test_count = 1
    train_count = count - validation_count - test_count
    assignment = {}
    for name in ordered[:train_count]:
        assignment[name] = "train"
    for name in ordered[train_count:train_count + validation_count]:
        assignment[name] = "validation"
    for name in ordered[train_count + validation_count:]:
        assignment[name] = "test"
    return assignment


def session_source(session):
    summary = session / "session_summary.json"
    if not summary.exists():
        return "local_capture"
    try:
        return json.loads(summary.read_text(encoding="utf-8")).get("source", "local_capture")
    except (json.JSONDecodeError, OSError):
        return "local_capture"


def main():
    labels = tuple(CONFIG["labels"].values())
    sessions = sorted(path for path in SESSIONS.glob("*") if path.is_dir())
    local_sessions = [session for session in sessions if session_source(session) != "public_auxiliary"]
    if len(local_sessions) < 3:
        raise RuntimeError("최소 3개의 독립 촬영 세션이 필요합니다.")
    assignments = assign_sessions(session.name for session in local_sessions)
    assignments.update({session.name: "train" for session in sessions if session_source(session) == "public_auxiliary"})
    staging = PREPARED.with_name(PREPARED.name + "_next")
    if staging.exists():
        shutil.rmtree(staging)
    for split in ("train", "validation", "test"):
        for label in labels:
            (staging / split / label).mkdir(parents=True, exist_ok=True)

    manifest = []
    for session in sessions:
        split = assignments[session.name]
        for label in labels:
            for image in sorted((session / label).glob("*.jpg")):
                destination = staging / split / label / f"{session.name}__{image.name}"
                shutil.copy2(image, destination)
                final_destination = PREPARED / split / label / destination.name
                manifest.append({"session": session.name, "source": session_source(session), "split": split, "label": label, "file": str(final_destination.relative_to(ROOT))})

    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (staging / "split_assignment.json").write_text(
        json.dumps(assignments, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if PREPARED.exists():
        shutil.rmtree(PREPARED)
    staging.rename(PREPARED)
    counts = {}
    for split in ("train", "validation", "test"):
        counts[split] = {label: len(list((PREPARED / split / label).glob("*.jpg"))) for label in labels}
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
