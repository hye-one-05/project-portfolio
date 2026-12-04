"""FORWARD/BACKWARD/HOVER 개인 보정용 손 크기·수평 점수 기록기."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "models" / "gesture_recognizer.task"
PHASE_KEYS = {
    "1": "stationary_open_palm",
    "2": "forward_push",
    "3": "backward_pull",
    "4": "hover_horizontal",
    "5": "vertical_open_palm",
}


def hand_scale(landmarks):
    points = np.array([(p.x, p.y) for p in landmarks])
    return float(
        0.45 * np.linalg.norm(points[5] - points[17])
        + 0.30 * np.linalg.norm(points[0] - points[9])
        + 0.25 * np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    )


def horizontal_score(world):
    if not world:
        return 0.0
    wrist = np.array([world[0].x, world[0].y, world[0].z])
    index = np.array([world[5].x, world[5].y, world[5].z]) - wrist
    pinky = np.array([world[17].x, world[17].y, world[17].z]) - wrist
    normal = np.cross(index, pinky)
    length = np.linalg.norm(normal)
    return 0.0 if length < 1e-8 else float(abs(normal[1]) / length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "motion_calibration.csv")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not camera.isOpened():
        raise RuntimeError("Camera open failed")
    phase = "stationary_open_palm"
    recording = False
    rows = []
    started = time.monotonic()
    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame read failed")
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                elapsed = time.monotonic() - started
                result = recognizer.recognize_for_video(image, int(elapsed * 1000))
                detected, scale, horizontal = False, 0.0, 0.0
                if result.hand_landmarks:
                    detected = True
                    scale = hand_scale(result.hand_landmarks[0])
                    world = result.hand_world_landmarks[0] if result.hand_world_landmarks else None
                    horizontal = horizontal_score(world)
                if recording:
                    rows.append({
                        "timestamp": f"{elapsed:.6f}", "phase": phase,
                        "hand_present": int(detected), "hand_scale": f"{scale:.8f}",
                        "horizontal_score": f"{horizontal:.8f}",
                    })
                color = (0,255,0) if recording else (0,220,255)
                cv2.rectangle(frame, (10,10), (850,140), (0,0,0), -1)
                cv2.putText(frame, f"Phase: {phase} | {'RECORDING' if recording else 'PAUSED'}", (25,45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
                cv2.putText(frame, f"Hand: {detected} | Scale: {scale:.4f} | Horizontal: {horizontal:.3f}", (25,82), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)
                cv2.putText(frame, "1 stationary  2 push  3 pull  4 hover  5 vertical | SPACE | Q", (25,120), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 2)
                cv2.imshow("Tello Motion Calibration", frame)
                key = cv2.waitKey(1) & 0xFF
                char = chr(key) if key != 255 else ""
                if char in PHASE_KEYS:
                    phase = PHASE_KEYS[char]
                    recording = False
                elif key == 32:
                    recording = not recording
                elif char.lower() == "q" or key == 27:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("timestamp","phase","hand_present","hand_scale","horizontal_score"))
        writer.writeheader(); writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
