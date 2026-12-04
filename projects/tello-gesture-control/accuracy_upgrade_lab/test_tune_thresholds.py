import unittest

from .tune_thresholds import binary_metrics, tune


class ThresholdTuningTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"actual": "open_palm", "predicted": "open_palm", "score": "0.95"},
            {"actual": "open_palm", "predicted": "open_palm", "score": "0.90"},
            {"actual": "none", "predicted": "open_palm", "score": "0.70"},
            {"actual": "closed_fist", "predicted": "closed_fist", "score": "0.93"},
            {"actual": "closed_fist", "predicted": "closed_fist", "score": "0.88"},
            {"actual": "thumb_left", "predicted": "closed_fist", "score": "0.62"},
            {"actual": "point_left", "predicted": "point_left", "score": "0.82"},
            {"actual": "point_left", "predicted": "point_left", "score": "0.78"},
            {"actual": "none", "predicted": "point_left", "score": "0.42"},
            {"actual": "none", "predicted": "none", "score": "0.90"},
        ]

    def test_safety_threshold_removes_false_positive(self):
        thresholds, details, gates = tune(self.rows, safety_precision=0.98)
        self.assertGreater(thresholds["open_palm"], 0.70)
        self.assertGreater(thresholds["closed_fist"], 0.62)
        self.assertTrue(gates["open_palm"])
        self.assertTrue(gates["closed_fist"])
        self.assertEqual(details["open_palm"]["precision"], 1.0)

    def test_binary_metrics(self):
        metrics = binary_metrics(self.rows, "point_left", 0.60)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)


if __name__ == "__main__":
    unittest.main()
