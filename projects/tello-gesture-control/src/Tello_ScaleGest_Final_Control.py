"""노트북 카메라 손 제스처로 DJI Tello를 제어하는 Scale-Gest 방식 앱.

Scale-Gest 논문의 적응형 해상도/프레임 간격/움직임 게이트 아이디어를
MediaPipe 손 인식에 적용한다. 공식 Scale-Gest 학습 가중치는 아니다.

키보드 안전장치: A 다음 Y=제스처 활성화, H=즉시 HOVER, L=즉시 착륙, Q=착륙 후 종료.
"""

import argparse
import atexit
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from djitellopy import Tello

from gesture_control_common import (
    draw_arrow, draw_hand, draw_hold_bar, horizontal_palm_score,
    four_finger_states, index_direction, motion_amount, robust_hand_scale, scale_velocity,
    thumb_rotation, update_motion_history,
)


CAMERA_INDEX = 0
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "gesture_recognizer.task"

START_HOLD_SECONDS = 2.0
LAND_HOLD_SECONDS = 2.0
MIN_GESTURE_SCORE = 0.50
MIN_PALM_SIZE = 0.055
MOTION_THRESHOLD = 0.13
HORIZONTAL_PALM_THRESHOLD = 0.72
HORIZONTAL_STABLE_FRAMES = 4
DIRECTION_STABLE_FRAMES = 5

RC_SPEED = 25                 # 0~100, 처음에는 낮은 속도로 설정
RC_SEND_INTERVAL = 0.10       # Tello RC 명령 전송 간격
MIN_TAKEOFF_BATTERY = 20
NO_HAND_HOVER_SECONDS = 0.55  # 손을 놓치면 자동 정지
NO_HAND_AUTO_LAND_SECONDS = 5.0
MAX_FLIGHT_SECONDS = 120.0
WATCHDOG_TIMEOUT_SECONDS = 1.5
ARM_CONFIRM_SECONDS = 5.0
MAX_IDLE_SKIP_SECONDS = 0.20
MOTION_GATE_THRESHOLD = 2.2
PROFILE_CHECK_SECONDS = 2.0
TARGET_FPS = 24.0


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    width: int
    height: int
    frame_stride: int


PROFILES = (
    RuntimeProfile("ECO", 320, 180, 3),
    RuntimeProfile("BALANCED", 480, 270, 2),
    RuntimeProfile("ACCURATE", 640, 360, 1),
)


class AdaptiveSelector:
    def __init__(self):
        self.index = 2
        self.last_check = time.monotonic()

    @property
    def profile(self):
        return PROFILES[self.index]

    def update(self, fps, now):
        if fps <= 0 or now - self.last_check < PROFILE_CHECK_SECONDS:
            return
        self.last_check = now
        # 너무 낮은 ECO 해상도는 손가락 방향 정확도를 떨어뜨려 사용하지 않는다.
        if fps < TARGET_FPS * 0.72 and self.index > 1:
            self.index -= 1
        elif fps > TARGET_FPS * 1.12 and self.index < len(PROFILES) - 1:
            self.index += 1


class SafeTelloController:
    """Tello 연결, RC 명령, 착륙 안전 처리를 한곳에서 관리한다."""

    RC_BY_ACTION = {
        "HOVER": (0, 0, 0, 0),
        "LEFT": (-RC_SPEED, 0, 0, 0),
        "RIGHT": (RC_SPEED, 0, 0, 0),
        "FORWARD": (0, RC_SPEED, 0, 0),
        "BACKWARD": (0, -RC_SPEED, 0, 0),
        "UP": (0, 0, RC_SPEED, 0),
        "DOWN": (0, 0, -RC_SPEED, 0),
        "ROTATE_LEFT": (0, 0, 0, -RC_SPEED),
        "ROTATE_RIGHT": (0, 0, 0, RC_SPEED),
    }

    def __init__(self):
        self.tello = Tello()
        self.connected = False
        self.airborne = False
        self.battery = None
        self.last_rc_at = 0.0
        self.last_action = "HOVER"
        self.flight_started_at = None
        self._heartbeat = time.monotonic()
        self._lock = threading.RLock()
        self._stop_watchdog = threading.Event()
        self._watchdog_thread = None

    def connect(self):
        self.tello.connect()
        self.battery = int(self.tello.get_battery())
        self.connected = True
        self._heartbeat = time.monotonic()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="tello-safety-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        print(f"Tello connected. Battery: {self.battery}%")

    def beat(self):
        self._heartbeat = time.monotonic()

    def _watchdog_loop(self):
        while not self._stop_watchdog.wait(0.20):
            if self.airborne and time.monotonic() - self._heartbeat > WATCHDOG_TIMEOUT_SECONDS:
                print("WATCHDOG: main loop stopped responding. Landing now.")
                try:
                    self.land()
                except Exception as error:
                    print(f"WATCHDOG landing failed: {error}")

    def takeoff(self):
        with self._lock:
            if self.airborne:
                return
            if self.battery is not None and self.battery < MIN_TAKEOFF_BATTERY:
                raise RuntimeError(
                    f"Battery {self.battery}% is below takeoff limit {MIN_TAKEOFF_BATTERY}%."
                )
            self.tello.takeoff()
            self.airborne = True
            self.flight_started_at = time.monotonic()
            self.last_action = "HOVER"
            self.send_hover(force=True)

    def send_action(self, action, now, force=False):
        with self._lock:
            if not self.airborne:
                return
            if not force and now - self.last_rc_at < RC_SEND_INTERVAL:
                return
            command = self.RC_BY_ACTION.get(action, self.RC_BY_ACTION["HOVER"])
            self.tello.send_rc_control(*command)
            self.last_rc_at = now
            self.last_action = action if action in self.RC_BY_ACTION else "HOVER"

    def send_hover(self, force=False):
        self.send_action("HOVER", time.monotonic(), force=force)

    def land(self):
        with self._lock:
            if not self.airborne:
                return
            self.send_hover(force=True)
            self.tello.land()
            self.airborne = False
            self.flight_started_at = None
            self.last_action = "HOVER"

    def close(self):
        self._stop_watchdog.set()
        with self._lock:
            if self.airborne:
                try:
                    self.land()
                except Exception as error:
                    print(f"Automatic landing failed: {error}")
            if self.connected:
                try:
                    self.tello.end()
                except Exception:
                    pass
                self.connected = False


class SignalTestController:
    """Tello에 연결하지 않고 제스처와 RC 매핑만 출력한다."""

    RC_BY_ACTION = SafeTelloController.RC_BY_ACTION

    def __init__(self):
        self.connected = False
        self.airborne = False
        self.battery = None
        self.last_action = "HOVER"
        self.flight_started_at = None

    def connect(self):
        print("SIGNAL TEST: Tello network is not used.")

    def beat(self):
        pass

    def takeoff(self):
        self.airborne = True
        self.flight_started_at = time.monotonic()
        self.last_action = "HOVER"
        print("[SIMULATED RC] START / TAKEOFF")

    def send_action(self, action, now, force=False):
        mapped = action if action in self.RC_BY_ACTION else "HOVER"
        if mapped != self.last_action or force:
            print(f"[SIMULATED RC] {mapped}: {self.RC_BY_ACTION[mapped]}")
        self.last_action = mapped

    def send_hover(self, force=False):
        self.send_action("HOVER", time.monotonic(), force=force)

    def land(self):
        if self.airborne:
            print("[SIMULATED RC] LAND")
        self.airborne = False
        self.flight_started_at = None
        self.last_action = "HOVER"

    def close(self):
        self.land()


def install_shutdown_handlers(controller):
    """정상 종료, Ctrl+C, 종료 신호에서 착륙 처리를 실행한다."""
    atexit.register(controller.close)

    def handle_signal(signum, _frame):
        print(f"Shutdown signal {signum} received. Landing if necessary.")
        controller.close()
        raise KeyboardInterrupt

    for signal_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        shutdown_signal = getattr(signal, signal_name, None)
        if shutdown_signal is not None:
            signal.signal(shutdown_signal, handle_signal)


def main(mode="signal-test"):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Gesture model not found: {MODEL_PATH}")

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )

    signal_test = mode == "signal-test"
    controller = SignalTestController() if signal_test else SafeTelloController()
    install_shutdown_handlers(controller)
    camera = None
    selector = AdaptiveSelector()
    fps_times = deque(maxlen=45)
    motion_history = deque()
    direction_history = deque(maxlen=DIRECTION_STABLE_FRAMES)
    horizontal_history = deque(maxlen=HORIZONTAL_STABLE_FRAMES)
    previous_gray = None
    latest_result = None
    last_inference = 0.0
    last_hand_seen = time.monotonic()
    frame_number = 0
    gesture_enabled = signal_test
    depth_action = "HOVER"
    current_action = "READY" if signal_test else "DISARMED"
    last_gesture = "None"
    hold_pose = "OTHER"
    hold_started_at = time.monotonic()
    event_label, event_until = None, 0.0
    arm_confirm_until = 0.0
    seen_actions = set()

    try:
        if signal_test:
            print("SIGNAL TEST MODE: no Tello connection and no flight commands.")
        else:
            print("FLIGHT MODE: connect the laptop to TELLO-xxxxxx Wi-Fi.")
        controller.connect()
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if not camera.isOpened():
            raise RuntimeError("Camera open failed. Close other camera/Jupyter processes.")

        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            start_time = time.monotonic()
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera frame read failed.")
                now = time.monotonic()
                controller.beat()
                frame_number += 1
                frame = cv2.flip(frame, 1)
                # 신호 검증은 정확도 우선: 최고 해상도에서 모든 프레임을 처리한다.
                profile = PROFILES[2] if signal_test else selector.profile

                gray_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
                motion = motion_amount(gray_small, previous_gray)
                previous_gray = gray_small
                stride_due = frame_number % profile.frame_stride == 0
                idle_timeout = now - last_inference >= MAX_IDLE_SKIP_SECONDS
                should_infer = signal_test or (
                    stride_due and (motion >= MOTION_GATE_THRESHOLD or idle_timeout)
                )

                if should_infer:
                    resized = cv2.resize(frame, (profile.width, profile.height))
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = int((now - start_time) * 1000)
                    latest_result = recognizer.recognize_for_video(image, timestamp_ms)
                    last_inference = now

                gesture_name, gesture_score = last_gesture, 0.0
                velocity, palm_horizontal = 0.0, 0.0
                hold_progress, hold_label = 0.0, ""

                if should_infer and latest_result is not None:
                    gesture_name = "None"
                    if latest_result.gestures and latest_result.gestures[0]:
                        category = latest_result.gestures[0][0]
                        gesture_score = float(category.score)
                        if gesture_score >= MIN_GESTURE_SCORE:
                            gesture_name = category.category_name
                    if gesture_name != last_gesture:
                        last_gesture = gesture_name
                        direction_history.clear()

                    if latest_result.hand_landmarks:
                        last_hand_seen = now
                        landmarks = latest_result.hand_landmarks[0]
                        if latest_result.hand_world_landmarks:
                            palm_horizontal = horizontal_palm_score(
                                latest_result.hand_world_landmarks[0]
                            )
                        horizontal_history.append(
                            palm_horizontal >= HORIZONTAL_PALM_THRESHOLD
                        )
                        is_horizontal = (
                            len(horizontal_history) == HORIZONTAL_STABLE_FRAMES
                            and all(horizontal_history)
                        )
                        hand_scale = robust_hand_scale(landmarks)
                        extended_fingers = sum(four_finger_states(landmarks))
                        open_hand_geometry = extended_fingers >= 3
                        new_hold_pose = (
                            "OPEN"
                            if gesture_name == "Open_Palm" and open_hand_geometry
                            else "FIST"
                            if gesture_name == "Closed_Fist"
                            else "OTHER"
                        )
                        if new_hold_pose != hold_pose:
                            hold_pose = new_hold_pose
                            hold_started_at = now
                        held_seconds = now - hold_started_at

                        if not gesture_enabled:
                            current_action = "DISARMED"
                        elif not controller.airborne:
                            if hold_pose == "OPEN" and not is_horizontal:
                                current_action = "READY_TO_START"
                                hold_progress = held_seconds / START_HOLD_SECONDS
                                hold_label = "Hold open palm to START"
                                if held_seconds >= START_HOLD_SECONDS:
                                    controller.takeoff()
                                    current_action, depth_action = "HOVER", "HOVER"
                                    event_label, event_until = "START", now + 1.0
                                    hold_started_at = now
                            else:
                                current_action = "READY"
                        elif hold_pose == "FIST":
                            current_action = "READY_TO_LAND"
                            hold_progress = held_seconds / LAND_HOLD_SECONDS
                            hold_label = "Hold fist to LAND"
                            if held_seconds >= LAND_HOLD_SECONDS:
                                controller.land()
                                current_action, depth_action = "LANDED", "HOVER"
                                gesture_enabled = signal_test
                                event_label, event_until = "LAND", now + 1.0
                                hold_started_at = now
                        elif is_horizontal:
                            current_action, depth_action = "HOVER", "HOVER"
                            motion_history.clear()
                            direction_history.clear()
                        elif open_hand_geometry and hand_scale >= MIN_PALM_SIZE:
                            update_motion_history(motion_history, now, hand_scale)
                            velocity = scale_velocity(motion_history)
                            if velocity >= MOTION_THRESHOLD:
                                depth_action = "FORWARD"
                            elif velocity <= -MOTION_THRESHOLD:
                                depth_action = "BACKWARD"
                            current_action = depth_action
                            direction_history.clear()
                        else:
                            motion_history.clear()
                            raw_direction = index_direction(landmarks) or thumb_rotation(landmarks)
                            if raw_direction:
                                direction_history.append(raw_direction)
                                if (
                                    len(direction_history) == DIRECTION_STABLE_FRAMES
                                    and len(set(direction_history)) == 1
                                ):
                                    current_action = raw_direction
                            else:
                                direction_history.clear()
                                current_action = "HOVER"
                    else:
                        horizontal_history.clear()

                # 손 추적 상실 시 잠긴 전진/후진도 해제하고 즉시 정지한다.
                if controller.airborne and now - last_hand_seen > NO_HAND_HOVER_SECONDS:
                    current_action, depth_action = "HOVER", "HOVER"
                    motion_history.clear()
                    direction_history.clear()

                # 손을 오래 놓치거나 최대 비행시간을 넘기면 자동으로 착륙한다.
                if controller.airborne and now - last_hand_seen > NO_HAND_AUTO_LAND_SECONDS:
                    print("Hand tracking lost for 5 seconds. Auto landing.")
                    controller.land()
                    gesture_enabled = signal_test
                    current_action, depth_action = "LANDED", "HOVER"
                    event_label, event_until = "LAND", now + 1.0
                if (
                    not signal_test
                    and controller.airborne
                    and controller.flight_started_at is not None
                    and now - controller.flight_started_at > MAX_FLIGHT_SECONDS
                ):
                    print("Maximum flight time reached. Auto landing.")
                    controller.land()
                    gesture_enabled = False
                    current_action, depth_action = "LANDED", "HOVER"
                    event_label, event_until = "LAND", now + 1.0

                if controller.airborne:
                    controller.send_action(current_action, now)

                fps_times.append(now)
                fps = (len(fps_times) - 1) / max(fps_times[-1] - fps_times[0], 1e-6)
                if not signal_test:
                    selector.update(fps, now)
                display_action = event_label if now < event_until else current_action
                if display_action in {
                    "START", "LAND", "HOVER", "UP", "DOWN", "LEFT", "RIGHT",
                    "FORWARD", "BACKWARD", "ROTATE_LEFT", "ROTATE_RIGHT",
                }:
                    seen_actions.add(display_action)
                if latest_result and latest_result.hand_landmarks:
                    draw_hand(frame, latest_result.hand_landmarks[0])
                if signal_test:
                    if display_action == "START":
                        simulated_state = "TAKING OFF"
                    elif display_action == "LAND" or not controller.airborne:
                        simulated_state = "LANDED"
                    elif display_action == "HOVER":
                        simulated_state = "AIRBORNE - HOVERING"
                    elif display_action == "READY_TO_LAND":
                        simulated_state = "AIRBORNE - WAITING TO LAND"
                    else:
                        simulated_state = f"AIRBORNE - {display_action}"
                    cv2.rectangle(frame, (10, 10), (720, 145), (0, 0, 0), -1)
                    cv2.putText(frame, "SIGNAL TEST - NO COMMAND SENT TO TELLO", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 220, 255), 2)
                    cv2.putText(frame, f"Recognized command: {display_action}", (25, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                    cv2.putText(frame, f"Simulated drone state: {simulated_state}", (25, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                    cv2.putText(frame, "Q: quit test", (20, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
                    window_title = "Gesture Signal Test"
                else:
                    draw_arrow(frame, display_action)
                    if hold_label:
                        draw_hold_bar(frame, hold_progress, hold_label)
                    state = "FLYING" if controller.airborne else ("ARMED" if gesture_enabled else "DISARMED")
                    battery_text = "N/A" if controller.battery is None else f"{controller.battery}%"
                    cv2.putText(frame, f"REAL FLIGHT | {state} | Battery {battery_text}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 220, 255), 2)
                    cv2.putText(frame, f"Profile {profile.name} {profile.width}x{profile.height}/{profile.frame_stride} | FPS {fps:.1f}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
                    cv2.putText(frame, f"Gesture {gesture_name} ({gesture_score:.2f}) | Action {display_action}", (20, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 255, 0), 2)
                    cv2.putText(frame, f"Depth latch {depth_action} | Push/Pull {velocity:+.3f}/s", (20, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 210, 0), 2)
                    cv2.putText(frame, f"Horizontal {palm_horizontal:.2f} | Motion {motion:.1f}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 255, 180), 2)
                    cv2.putText(frame, "A then Y: ARM   H: HOVER   L: LAND   Q: LAND+QUIT", (20, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
                    window_title = "Tello Scale-Gest Final Control"
                cv2.imshow(window_title, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("a") and not signal_test and not controller.airborne:
                    if controller.battery is not None and controller.battery < MIN_TAKEOFF_BATTERY:
                        print(f"Cannot arm: battery is {controller.battery}%.")
                    else:
                        arm_confirm_until = now + ARM_CONFIRM_SECONDS
                        print("ARM requested. Press Y within 5 seconds to confirm.")
                elif (
                    key == ord("y")
                    and not signal_test
                    and not controller.airborne
                    and now <= arm_confirm_until
                ):
                        gesture_enabled = True
                        current_action = "READY"
                        last_gesture = "None"
                        hold_pose = "OTHER"
                        hold_started_at = now
                        arm_confirm_until = 0.0
                        print("Gesture control ARMED. Open palm for 2 seconds to take off.")
                elif key == ord("h"):
                    depth_action = current_action = "HOVER"
                    controller.send_hover(force=True)
                elif key == ord("l"):
                    controller.land()
                    gesture_enabled = signal_test
                    depth_action, current_action = "HOVER", "LANDED"
                elif key == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Interrupted. Landing if necessary.")
    except Exception as error:
        print(f"Fatal error: {error}. Landing if necessary.")
        raise
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        controller.close()
        print("Tello control closed safely.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("signal-test", "flight"),
        default="signal-test",
        help="signal-test never connects to Tello; flight enables real commands",
    )
    main(parser.parse_args().mode)
