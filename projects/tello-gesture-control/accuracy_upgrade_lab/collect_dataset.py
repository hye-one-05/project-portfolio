"""세션 단위 Tello 손 제스처 이미지 수집기.

실제 Tello에 연결하지 않으며 노트북 카메라만 사용한다.
숫자 키로 클래스를 선택하고 SPACE로 자동 촬영을 시작/정지한다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
DEFAULT_MODEL = ROOT.parent / "models" / "gesture_recognizer.task"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def robust_hand_scale(landmarks):
    points = np.array([(point.x, point.y) for point in landmarks], dtype=float)
    palm_width = np.linalg.norm(points[5] - points[17])
    palm_height = np.linalg.norm(points[0] - points[9])
    bbox_diagonal = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    return float(0.45 * palm_width + 0.30 * palm_height + 0.25 * bbox_diagonal)


def frame_quality(frame, landmarks, config):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hand_size = robust_hand_scale(landmarks)
    reasons = []
    if brightness < config["minimum_brightness"]:
        reasons.append("DARK")
    if brightness > config["maximum_brightness"]:
        reasons.append("BRIGHT")
    if blur_score < config["minimum_blur_score"]:
        reasons.append("BLUR")
    if hand_size < config["minimum_hand_size"]:
        reasons.append("HAND_SMALL")
    return not reasons, reasons, brightness, blur_score, hand_size


def draw_landmarks(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    connections = (
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
        (13,17),(17,18),(18,19),(19,20),(0,17),
    )
    for start, end in connections:
        cv2.line(frame, points[start], points[end], (40, 210, 255), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 255, 0), -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", help="예: user01_day1_bright")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    config = load_config()
    session = args.session or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session_dir = ROOT / "dataset" / "sessions" / session
    for label in config["labels"].values():
        (session_dir / label).mkdir(parents=True, exist_ok=True)

    if not args.model.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {args.model}")

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    camera = cv2.VideoCapture(config["camera_index"], cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config["capture_width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config["capture_height"])
    if not camera.isOpened():
        raise RuntimeError("Camera open failed. Close other camera programs.")

    selected = "none"
    capturing = False
    last_saved = 0.0
    counters = Counter()
    started = time.monotonic()

    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame read failed")
                frame = cv2.flip(frame, 1)
                clean_frame = frame.copy()
                rgb = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.monotonic() - started) * 1000)
                result = recognizer.recognize_for_video(image, timestamp_ms)
                quality_ok, reasons = False, ["NO_HAND"]
                metrics = (0.0, 0.0, 0.0)
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks(frame, landmarks)
                    quality_ok, reasons, *metrics = frame_quality(clean_frame, landmarks, config)

                now = time.monotonic()
                if capturing and quality_ok and now - last_saved >= config["capture_interval_seconds"]:
                    filename = session_dir / selected / f"{selected}_{counters[selected]:06d}.jpg"
                    # 학습 이미지에는 관절선과 상태 텍스트를 포함하지 않습니다.
                    cv2.imwrite(str(filename), clean_frame)
                    counters[selected] += 1
                    last_saved = now

                status = "CAPTURE" if capturing else "PAUSED"
                color = (0, 255, 0) if quality_ok else (0, 80, 255)
                cv2.rectangle(frame, (10, 10), (760, 150), (0, 0, 0), -1)
                cv2.putText(frame, f"Session: {session}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)
                cv2.putText(frame, f"Label: {selected} | {status} | Saved: {counters[selected]}", (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2)
                cv2.putText(frame, f"Quality: {'OK' if quality_ok else ','.join(reasons)}", (25, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
                cv2.putText(frame, "0-9 label | SPACE capture | Q quit", (25, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
                cv2.imshow("Tello Gesture Dataset Collector", frame)
                key = cv2.waitKey(1) & 0xFF
                key_char = chr(key) if key != 255 else ""
                if key_char in config["labels"]:
                    selected = config["labels"][key_char]
                    capturing = False
                elif key == 32:
                    capturing = not capturing
                elif key_char.lower() == "q" or key == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    summary = {"session": session, "source": "local_capture", "counts": dict(counters), "created_at": datetime.now().isoformat()}
    (session_dir / "session_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
