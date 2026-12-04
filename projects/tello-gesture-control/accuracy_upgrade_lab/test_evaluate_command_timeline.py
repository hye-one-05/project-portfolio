import unittest

from accuracy_upgrade_lab.evaluate_command_timeline import evaluate


def rows_for_segments(error=None):
    rows = []
    commands = ("NONE", "START", "HOVER", "UP", "DOWN", "LEFT", "RIGHT",
                "FORWARD", "BACKWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "LAND")
    timestamp = 0.0
    for command in commands:
        for index in range(50):
            predicted = command
            delay = 40 if command in ("START", "LAND") else 2
            if index < delay and command != "NONE":
                predicted = "NONE"
            rows.append({"timestamp": timestamp, "expected_command": command, "predicted_command": predicted})
            timestamp += 0.05
    if error:
        rows[0]["predicted_command"] = error
    return rows


class CommandTimelineEvaluationTests(unittest.TestCase):
    def test_clean_timeline_reports_latency_and_passes(self):
        result = evaluate(rows_for_segments())
        self.assertEqual(result["false_start_land_count"], 0)
        self.assertAlmostEqual(result["response_latency_p95_seconds"], 0.10, places=6)
        self.assertTrue(result["start_land_hold_valid"])
        self.assertTrue(result["approved_for_simulation_integration"])

    def test_false_start_blocks_approval(self):
        result = evaluate(rows_for_segments("START"))
        self.assertEqual(result["false_start_land_count"], 1)
        self.assertFalse(result["approved_for_simulation_integration"])

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([{"timestamp": 0, "expected_command": "FLY", "predicted_command": "NONE"}])


if __name__ == "__main__":
    unittest.main()
