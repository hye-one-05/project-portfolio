import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from accuracy_upgrade_lab.tune_motion_parameters import main, tune_parameters


def synthetic_rows():
    rows = []

    def add_phase(phase, start, scales, scores):
        for index, (scale, score) in enumerate(zip(scales, scores)):
            rows.append({
                "timestamp": str(start + index * 0.05),
                "phase": phase,
                "hand_present": "1",
                "hand_scale": str(scale),
                "horizontal_score": str(score),
            })

    count = 60
    times = [index * 0.05 for index in range(count)]
    add_phase(
        "stationary_open_palm", 0.0,
        [0.15 * math.exp(0.004 * math.sin(index / 3)) for index in range(count)],
        [0.5] * count,
    )
    add_phase("forward_push", 10.0, [0.11 * math.exp(0.32 * t) for t in times], [0.5] * count)
    add_phase("backward_pull", 20.0, [0.28 * math.exp(-0.30 * t) for t in times], [0.5] * count)
    add_phase("hover_horizontal", 30.0, [0.15] * count, [0.84 + 0.03 * math.sin(i) for i in range(count)])
    add_phase("vertical_open_palm", 40.0, [0.15] * count, [0.30 + 0.04 * math.sin(i) for i in range(count)])
    return rows


class MotionParameterTuningTests(unittest.TestCase):
    def test_clean_calibration_passes_and_separates_motion(self):
        result = tune_parameters(synthetic_rows())
        self.assertTrue(result["motion_gate_passed"])
        self.assertTrue(result["horizontal_gate_passed"])
        self.assertGreater(result["depth_enter_threshold"], result["depth_release_threshold"])
        self.assertLess(result["depth_enter_threshold"], 0.30)
        self.assertGreater(result["horizontal_threshold"], 0.34)
        self.assertLess(result["horizontal_threshold"], 0.84)

    def test_insufficient_data_fails_without_unsafe_thresholds(self):
        result = tune_parameters(synthetic_rows()[:8])
        self.assertFalse(result["motion_gate_passed"])
        self.assertFalse(result["horizontal_gate_passed"])
        self.assertEqual(result["depth_enter_threshold"], 0.13)
        self.assertEqual(result["depth_release_threshold"], 0.06)


if __name__ == "__main__":
    unittest.main()
