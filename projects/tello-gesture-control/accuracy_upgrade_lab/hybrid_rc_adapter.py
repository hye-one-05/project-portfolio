"""HybridCommandEngine 결정을 Tello RC 호출로 바꾸는 독립 안전 계층.

실제 djitellopy 객체와 FakeTelloBackend 모두 같은 최소 인터페이스를 사용한다.
이 모듈 자체는 djitellopy를 import하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hybrid_core import Decision


RC_SPEED = 25
RC_BY_COMMAND = {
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


@dataclass(frozen=True)
class AdapterResult:
    sent: bool
    action: str
    reason: str


class SafeRCAdapter:
    def __init__(
        self,
        backend,
        minimum_battery=20,
        rc_interval=0.10,
        arm_confirm_seconds=5.0,
        watchdog_seconds=1.5,
        max_flight_seconds=120.0,
    ):
        self.backend = backend
        self.minimum_battery = minimum_battery
        self.rc_interval = rc_interval
        self.arm_confirm_seconds = arm_confirm_seconds
        self.watchdog_seconds = watchdog_seconds
        self.max_flight_seconds = max_flight_seconds
        self.connected = False
        self.airborne = False
        self.armed = False
        self.battery = None
        self.arm_requested_at = None
        self.last_rc_at = float("-inf")
        self.last_heartbeat = 0.0
        self.flight_started_at = None

    def connect(self, now=0.0):
        self.backend.connect()
        self.battery = int(self.backend.get_battery())
        self.connected = True
        self.last_heartbeat = now
        return self.battery

    def request_arm(self, now):
        if not self.connected or self.airborne:
            return False
        self.arm_requested_at = now
        return True

    def confirm_arm(self, now):
        if self.arm_requested_at is None or now - self.arm_requested_at > self.arm_confirm_seconds:
            self.arm_requested_at = None
            return False
        if self.battery is None or self.battery < self.minimum_battery:
            self.arm_requested_at = None
            return False
        self.armed = True
        self.arm_requested_at = None
        return True

    def beat(self, now):
        self.last_heartbeat = now

    def _send_rc(self, command, now, force=False):
        if not self.airborne:
            return AdapterResult(False, command, "GROUNDED")
        if not force and now - self.last_rc_at < self.rc_interval:
            return AdapterResult(False, command, "RATE_LIMIT")
        self.backend.send_rc_control(*RC_BY_COMMAND.get(command, RC_BY_COMMAND["HOVER"]))
        self.last_rc_at = now
        return AdapterResult(True, command, "RC_SENT")

    def takeoff(self, now):
        if not self.connected:
            return AdapterResult(False, "START", "NOT_CONNECTED")
        if not self.armed:
            return AdapterResult(False, "START", "NOT_ARMED")
        if self.battery is None or self.battery < self.minimum_battery:
            return AdapterResult(False, "START", "LOW_BATTERY")
        if self.airborne:
            return AdapterResult(False, "START", "ALREADY_AIRBORNE")
        self.backend.takeoff()
        self.airborne = True
        self.flight_started_at = now
        self.armed = False
        self._send_rc("HOVER", now, force=True)
        return AdapterResult(True, "START", "TAKEOFF_SENT")

    def land(self, now, reason="LAND_SENT"):
        if not self.airborne:
            return AdapterResult(False, "LAND", "ALREADY_GROUNDED")
        self._send_rc("HOVER", now, force=True)
        self.backend.land()
        self.airborne = False
        self.armed = False
        self.flight_started_at = None
        return AdapterResult(True, "LAND", reason)

    def handle(self, decision: Decision, now):
        self.beat(now)
        if decision.command == "START" and decision.applied:
            return self.takeoff(now)
        if decision.command == "LAND" and decision.applied:
            return self.land(now)
        if decision.command in RC_BY_COMMAND:
            # 상태기계가 아직 후보만 표시하는 경우 이동 명령을 보내지 않는다.
            if decision.command != "HOVER" and not decision.applied:
                return AdapterResult(False, decision.command, "UNCONFIRMED_DECISION")
            return self._send_rc(decision.command, now)
        return AdapterResult(False, decision.command, "NO_RC_MAPPING")

    def check_safety(self, now):
        if not self.airborne:
            return AdapterResult(False, "NONE", "GROUNDED")
        if now - self.last_heartbeat > self.watchdog_seconds:
            return self.land(now, "WATCHDOG_LAND")
        if self.flight_started_at is not None and now - self.flight_started_at > self.max_flight_seconds:
            return self.land(now, "MAX_FLIGHT_LAND")
        return AdapterResult(False, "NONE", "SAFE")

    def emergency_hover(self, now):
        return self._send_rc("HOVER", now, force=True)

    def close(self, now):
        if self.airborne:
            self.land(now, "CLOSE_LAND")
        if self.connected:
            self.backend.end()
            self.connected = False


class FakeTelloBackend:
    def __init__(self, battery=100):
        self.battery = battery
        self.calls = []

    def connect(self):
        self.calls.append(("connect",))

    def get_battery(self):
        self.calls.append(("get_battery",))
        return self.battery

    def takeoff(self):
        self.calls.append(("takeoff",))

    def send_rc_control(self, left_right, forward_backward, up_down, yaw):
        self.calls.append(("rc", left_right, forward_backward, up_down, yaw))

    def land(self):
        self.calls.append(("land",))

    def end(self):
        self.calls.append(("end",))
