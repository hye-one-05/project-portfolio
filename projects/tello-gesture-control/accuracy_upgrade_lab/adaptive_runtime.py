"""Latency-aware inference scheduling without duplicating gesture votes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    width: int
    height: int
    frame_interval: int


PROFILES = (
    RuntimeProfile("BALANCED", 480, 270, 2),
    RuntimeProfile("ACCURATE", 640, 360, 1),
)


class AdaptiveInferenceScheduler:
    """Switch profiles only after sustained load changes to prevent oscillation."""

    def __init__(
        self,
        downgrade_p95_ms=34.0,
        upgrade_p95_ms=22.0,
        downgrade_samples=45,
        upgrade_samples=180,
        window_size=60,
    ):
        if upgrade_p95_ms >= downgrade_p95_ms:
            raise ValueError("upgrade threshold must be below downgrade threshold")
        self.downgrade_p95_ms = float(downgrade_p95_ms)
        self.upgrade_p95_ms = float(upgrade_p95_ms)
        self.downgrade_samples = int(downgrade_samples)
        self.upgrade_samples = int(upgrade_samples)
        self.latencies = deque(maxlen=int(window_size))
        self.profile_index = 1
        self.frame_index = 0
        self.overloaded = 0
        self.underloaded = 0

    @property
    def profile(self):
        return PROFILES[self.profile_index]

    def should_infer(self):
        current = self.frame_index
        self.frame_index += 1
        return current % self.profile.frame_interval == 0

    @staticmethod
    def _percentile(values, fraction):
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        weight = position - low
        return ordered[low] * (1 - weight) + ordered[high] * weight

    def observe_latency(self, latency_ms):
        self.latencies.append(float(latency_ms))
        if len(self.latencies) < min(20, self.latencies.maxlen):
            return False
        p95 = self._percentile(self.latencies, 0.95)
        changed = False
        if self.profile.name == "ACCURATE":
            self.overloaded = self.overloaded + 1 if p95 > self.downgrade_p95_ms else 0
            self.underloaded = 0
            if self.overloaded >= self.downgrade_samples:
                self.profile_index = 0
                self.overloaded = 0
                changed = True
        else:
            self.underloaded = self.underloaded + 1 if p95 < self.upgrade_p95_ms else 0
            self.overloaded = 0
            if self.underloaded >= self.upgrade_samples:
                self.profile_index = 1
                self.underloaded = 0
                changed = True
        if changed:
            self.latencies.clear()
            self.frame_index = 0
        return changed

    def snapshot(self):
        p95 = self._percentile(self.latencies, 0.95) if self.latencies else 0.0
        return {"profile": self.profile.name, "latency_p95_ms": p95}
