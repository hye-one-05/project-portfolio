"""학습 모델 출력과 Tello 안전 명령 사이의 순수 Python 상태기계.

MediaPipe/OpenCV/Tello에 의존하지 않아 합성 입력으로 회귀 테스트할 수 있다.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass


POSE_TO_COMMAND = {
    "hover_palm": "HOVER",
    "point_up": "UP",
    "point_down": "DOWN",
    "point_left": "LEFT",
    "point_right": "RIGHT",
    "thumb_left": "ROTATE_LEFT",
    "thumb_right": "ROTATE_RIGHT",
}

DEFAULT_THRESHOLDS = {
    "open_palm": 0.80,
    "closed_fist": 0.80,
    "hover_palm": 0.65,
    "point_up": 0.65,
    "point_down": 0.65,
    "point_left": 0.65,
    "point_right": 0.65,
    "thumb_left": 0.70,
    "thumb_right": 0.70,
    "none": 0.0,
}


@dataclass(frozen=True)
class Observation:
    timestamp: float
    pose: str = "none"
    score: float = 0.0
    hand_present: bool = True
    hand_scale: float = 0.0
    horizontal_score: float = 0.0
    inference_age_ms: float = 0.0
    runner_up_score: float = 0.0


@dataclass(frozen=True)
class Decision:
    command: str
    applied: bool
    state: str
    stable_pose: str
    depth_velocity: float
    reason: str


class HybridCommandEngine:
    def __init__(
        self,
        vote_window=7,
        required_votes=5,
        hold_seconds=2.0,
        horizontal_threshold=0.72,
        max_result_age_ms=200.0,
        no_hand_hover_seconds=0.55,
        no_hand_land_seconds=5.0,
        depth_enter_threshold=0.13,
        depth_release_threshold=0.06,
        min_class_margin=0.10,
        thresholds=None,
    ):
        self.vote_window = vote_window
        self.required_votes = required_votes
        self.hold_seconds = hold_seconds
        self.horizontal_threshold = horizontal_threshold
        self.max_result_age_ms = max_result_age_ms
        self.no_hand_hover_seconds = no_hand_hover_seconds
        self.no_hand_land_seconds = no_hand_land_seconds
        self.depth_enter_threshold = depth_enter_threshold
        self.depth_release_threshold = depth_release_threshold
        self.min_class_margin = min_class_margin
        self.thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
        self.pose_history = deque(maxlen=vote_window)
        self.scale_history = deque()
        self.airborne = False
        self.last_hand_seen = None
        self.hold_pose = "none"
        self.hold_started = None
        self.depth_latch = "HOVER"
        self.last_command = "NONE"

    @property
    def state(self):
        return "AIRBORNE" if self.airborne else "LANDED"

    def _stable_pose(self):
        if len(self.pose_history) < self.required_votes:
            return "none"
        counts = Counter(value for value in self.pose_history if value != "none")
        if not counts:
            return "none"
        pose, count = counts.most_common(1)[0]
        return pose if count >= self.required_votes else "none"

    def _update_hold(self, pose, now):
        if pose != self.hold_pose:
            self.hold_pose = pose
            self.hold_started = now
        if self.hold_started is None:
            self.hold_started = now
        return now - self.hold_started

    def _update_scale(self, now, scale):
        if scale <= 0:
            return 0.0
        self.scale_history.append((now, math.log(max(scale, 1e-6))))
        while self.scale_history and now - self.scale_history[0][0] > 0.80:
            self.scale_history.popleft()
        if len(self.scale_history) < 5:
            return 0.0
        times = [item[0] - self.scale_history[0][0] for item in self.scale_history]
        values = [item[1] for item in self.scale_history]
        if times[-1] < 0.35:
            return 0.0
        mean_t = sum(times) / len(times)
        mean_v = sum(values) / len(values)
        denominator = sum((value - mean_t) ** 2 for value in times)
        if denominator < 1e-12:
            return 0.0
        return sum((t - mean_t) * (v - mean_v) for t, v in zip(times, values)) / denominator

    def _lost_hand(self, now, reason):
        self.pose_history.clear()
        self.scale_history.clear()
        self.depth_latch = "HOVER"
        if self.last_hand_seen is None:
            self.last_hand_seen = now
        lost_for = now - self.last_hand_seen
        if self.airborne and lost_for >= self.no_hand_land_seconds:
            self.airborne = False
            self.last_command = "LAND"
            return Decision("LAND", True, self.state, "none", 0.0, reason + ":AUTO_LAND")
        if self.airborne and lost_for >= self.no_hand_hover_seconds:
            self.last_command = "HOVER"
            return Decision("HOVER", True, self.state, "none", 0.0, reason + ":HOVER")
        command = "HOVER" if self.airborne else "NONE"
        return Decision(command, False, self.state, "none", 0.0, reason)

    def process(self, observation: Observation):
        now = observation.timestamp
        if observation.inference_age_ms > self.max_result_age_ms:
            return self._lost_hand(now, "STALE_RESULT")
        if not observation.hand_present:
            return self._lost_hand(now, "NO_HAND")
        self.last_hand_seen = now

        threshold = self.thresholds.get(observation.pose, 1.0)
        score_margin = observation.score - observation.runner_up_score
        confident = observation.score >= threshold and score_margin >= self.min_class_margin
        filtered_pose = observation.pose if confident else "none"
        self.pose_history.append(filtered_pose)
        stable_pose = self._stable_pose()
        held = self._update_hold(stable_pose, now)

        geometric_hover = stable_pose == "open_palm" and observation.horizontal_score >= self.horizontal_threshold
        if geometric_hover or stable_pose == "hover_palm":
            self.scale_history.clear()
            self.depth_latch = "HOVER"
            if self.airborne:
                self.last_command = "HOVER"
                return Decision("HOVER", True, self.state, stable_pose, 0.0, "EXPLICIT_HOVER")

        if not self.airborne:
            self.scale_history.clear()
            if stable_pose == "open_palm" and held >= self.hold_seconds:
                self.airborne = True
                self.last_command = "START"
                self.hold_started = now
                return Decision("START", True, self.state, stable_pose, 0.0, "HOLD_CONFIRMED")
            return Decision("READY_TO_START" if stable_pose == "open_palm" else "NONE", False, self.state, stable_pose, 0.0, "GROUND_SAFE")

        if stable_pose == "closed_fist":
            self.scale_history.clear()
            self.depth_latch = "HOVER"
            if held >= self.hold_seconds:
                self.airborne = False
                self.last_command = "LAND"
                self.hold_started = now
                return Decision("LAND", True, self.state, stable_pose, 0.0, "HOLD_CONFIRMED")
            return Decision("READY_TO_LAND", False, self.state, stable_pose, 0.0, "LAND_HOLD")

        if stable_pose == "open_palm":
            velocity = self._update_scale(now, observation.hand_scale)
            if velocity >= self.depth_enter_threshold:
                self.depth_latch = "FORWARD"
            elif velocity <= -self.depth_enter_threshold:
                self.depth_latch = "BACKWARD"
            elif self.depth_latch == "FORWARD" and velocity < self.depth_release_threshold:
                pass
            elif self.depth_latch == "BACKWARD" and velocity > -self.depth_release_threshold:
                pass
            self.last_command = self.depth_latch
            return Decision(self.depth_latch, self.depth_latch != "HOVER", self.state, stable_pose, velocity, "DEPTH_TRACK")

        self.scale_history.clear()
        command = POSE_TO_COMMAND.get(stable_pose)
        if command:
            self.last_command = command
            return Decision(command, True, self.state, stable_pose, 0.0, "STABLE_STATIC_POSE")
        return Decision("HOVER", False, self.state, stable_pose, 0.0, "NO_STABLE_COMMAND")
