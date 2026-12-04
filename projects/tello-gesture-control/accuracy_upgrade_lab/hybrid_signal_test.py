"""커스텀 .task 모델과 HybridCommandEngine을 사용하는 드론 미연결 테스트 앱."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

try:
    from .adaptive_runtime import AdaptiveInferenceScheduler
    from .hybrid_core import HybridCommandEngine, Observation
except ImportError:  # 파일을 직접 실행하는 경우
    from adaptive_runtime import AdaptiveInferenceScheduler
    from hybrid_core import HybridCommandEngine, Observation


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "exported_model" / "gesture_recognizer.task"
FALLBACK_MODEL = ROOT.parent / "models" / "gesture_recognizer.task"
ALIASES = {"Open_Palm": "open_palm", "Closed_Fist": "closed_fist", "Pointing_Up": "point_up", "None": "none"}
CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
)
LOG_COMMANDS = {"START", "LAND", "HOVER", "UP", "DOWN", "LEFT", "RIGHT", "FORWARD", "BACKWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "NONE"}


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


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    for start, end in CONNECTIONS:
        cv2.line(frame, points[start], points[end], (40, 210, 255), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 255, 0), -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--runtime-config", type=Path, default=ROOT / "runtime_config.json")
    parser.add_argument("--timeline-log", type=Path)
    args = parser.parse_args()
    model = args.model if args.model.exists() else FALLBACK_MODEL
    if not model.exists():
        raise FileNotFoundError(model)
    print("Model:", model)
    if model == FALLBACK_MODEL:
        print("NOTICE: baseline model only supports a subset of custom labels.")

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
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
    runtime_config = json.loads(args.runtime_config.read_text(encoding="utf-8"))
    temporal = runtime_config.get("temporal", {})
    engine = HybridCommandEngine(
        thresholds=runtime_config.get("class_thresholds"),
        vote_window=temporal.get("vote_window", 7),
        required_votes=temporal.get("required_votes", 5),
        min_class_margin=temporal.get("min_class_margin", 0.10),
        hold_seconds=temporal.get("hold_seconds", 2.0),
        horizontal_threshold=temporal.get("horizontal_threshold", 0.72),
        max_result_age_ms=temporal.get("max_result_age_ms", 200.0),
        depth_enter_threshold=temporal.get("depth_enter_threshold", 0.13),
        depth_release_threshold=temporal.get("depth_release_threshold", 0.06),
    )
    adaptive = runtime_config.get("adaptive_runtime", {})
    scheduler = AdaptiveInferenceScheduler(
        downgrade_p95_ms=adaptive.get("downgrade_p95_ms", 34.0),
        upgrade_p95_ms=adaptive.get("upgrade_p95_ms", 22.0),
        downgrade_samples=adaptive.get("downgrade_samples", 45),
        upgrade_samples=adaptive.get("upgrade_samples", 180),
    )
    started = time.monotonic()
    fps_times = []
    decision = None
    last_landmarks = None
    pose, score, runner_up_score, scale, horizontal, latency_ms = "none", 0.0, 0.0, 0.0, 0.0, 0.0
    expected_command = "NONE"
    key_labels = {
        ord("0"): "NONE", ord("1"): "START", ord("2"): "LAND", ord("3"): "HOVER",
        ord("w"): "UP", ord("s"): "DOWN", ord("a"): "LEFT", ord("d"): "RIGHT",
        ord("f"): "FORWARD", ord("b"): "BACKWARD",
        ord("z"): "ROTATE_LEFT", ord("x"): "ROTATE_RIGHT",
    }
    log_stream = args.timeline_log.open("w", newline="", encoding="utf-8") if args.timeline_log else None
    log_writer = csv.writer(log_stream) if log_stream else None
    if log_writer:
        log_writer.writerow(("timestamp", "expected_command", "predicted_command"))

    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame read failed")
                frame = cv2.flip(frame, 1)
                now = time.monotonic()
                if scheduler.should_infer():
                    profile = scheduler.profile
                    resized = cv2.resize(frame, (profile.width, profile.height))
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    infer_started = time.perf_counter()
                    result = recognizer.recognize_for_video(image, int((now - started) * 1000))
                    latency_ms = (time.perf_counter() - infer_started) * 1000
                    scheduler.observe_latency(latency_ms)
                    pose, score, runner_up_score, scale, horizontal = "none", 0.0, 0.0, 0.0, 0.0
                    present = bool(result.hand_landmarks)
                    if result.gestures and result.gestures[0]:
                        category = result.gestures[0][0]
                        pose = ALIASES.get(category.category_name, category.category_name)
                        score = float(category.score)
                        if len(result.gestures[0]) > 1:
                            runner_up_score = float(result.gestures[0][1].score)
                    if present:
                        landmarks = result.hand_landmarks[0]
                        last_landmarks = landmarks
                        scale = hand_scale(landmarks)
                        world = result.hand_world_landmarks[0] if result.hand_world_landmarks else None
                        horizontal = horizontal_score(world)
                    else:
                        last_landmarks = None
                    decision = engine.process(Observation(
                        timestamp=now, pose=pose, score=score, hand_present=present,
                        hand_scale=scale, horizontal_score=horizontal, inference_age_ms=latency_ms,
                        runner_up_score=runner_up_score,
                    ))
                    if log_writer:
                        logged_command = decision.command if decision.command in LOG_COMMANDS else "NONE"
                        log_writer.writerow((f"{now - started:.6f}", expected_command, logged_command))

                if decision is None:
                    continue
                if last_landmarks is not None:
                    draw_hand(frame, last_landmarks)

                fps_times.append(now)
                fps_times = [value for value in fps_times if now - value <= 1.0]
                fps = max(0, len(fps_times) - 1)
                cv2.rectangle(frame, (10, 10), (800, 205), (0,0,0), -1)
                lines = (
                    f"Model pose: {pose} ({score:.2f}, margin {score-runner_up_score:.2f}) | Stable: {decision.stable_pose}",
                    f"Command: {decision.command} | State: {decision.state}",
                    f"Depth velocity: {decision.depth_velocity:+.3f}/s | Horizontal: {horizontal:.2f}",
                    f"Inference: {latency_ms:.1f} ms | FPS: {fps} | Profile: {scheduler.profile.name}",
                    f"Reason: {decision.reason}",
                )
                for index, text in enumerate(lines):
                    color = (0,255,0) if index == 1 else (255,255,255)
                    cv2.putText(frame, text, (25, 42 + index * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
                cv2.putText(frame, f"Expected: {expected_command} | 0/1/2/3 W/S/A/D F/B Z/X", (20, 490), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
                cv2.putText(frame, "HYBRID SIGNAL TEST - NO TELLO COMMANDS - Q: quit", (20, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,220,255), 2)
                cv2.imshow("Tello Accuracy Upgrade Hybrid Test", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in key_labels:
                    expected_command = key_labels[key]
                if key in (ord("q"), 27):
                    break
    finally:
        if log_stream:
            log_stream.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
