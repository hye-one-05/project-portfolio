import unittest

from accuracy_upgrade_lab.select_model_candidate import candidate_metrics, select


def report(safety=0.99, direction=0.92, none=0.93, latency=20.0):
    classes = {
        "open_palm": {"precision": safety},
        "closed_fist": {"precision": safety},
        "none": {"recall": none},
    }
    for label in ("point_up", "point_down", "point_left", "point_right", "thumb_left", "thumb_right"):
        classes[label] = {"f1-score": direction}
    return {"classification_report": classes, "latency_ms": {"p95": latency}}


class SelectModelCandidateTests(unittest.TestCase):
    def test_safety_gate_rejects_otherwise_strong_candidate(self):
        metrics = candidate_metrics(report(safety=0.97, direction=0.99))
        self.assertFalse(metrics["eligible"])

    def test_safety_precision_has_selection_priority(self):
        safer = {"name": "safer", "metrics": candidate_metrics(report(safety=0.995, direction=0.91))}
        prettier = {"name": "prettier", "metrics": candidate_metrics(report(safety=0.99, direction=0.97))}
        self.assertEqual(select([prettier, safer])["name"], "safer")

    def test_no_candidate_when_all_fail(self):
        failed = {"name": "failed", "metrics": candidate_metrics(report(latency=80.0))}
        self.assertIsNone(select([failed]))


if __name__ == "__main__":
    unittest.main()
