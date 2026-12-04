import unittest

from accuracy_upgrade_lab.prepare_dataset import assign_sessions


class PrepareDatasetTests(unittest.TestCase):
    def test_three_sessions_fill_all_splits(self):
        assignment = assign_sessions(["session_a", "session_b", "session_c"])
        self.assertEqual(set(assignment.values()), {"train", "validation", "test"})

    def test_assignment_is_independent_of_input_order(self):
        forward = assign_sessions(["a", "b", "c", "d", "e", "f"])
        reverse = assign_sessions(["f", "e", "d", "c", "b", "a"])
        self.assertEqual(forward, reverse)

    def test_more_sessions_keep_train_largest(self):
        assignment = assign_sessions([f"session_{index}" for index in range(10)])
        counts = {split: list(assignment.values()).count(split) for split in ("train", "validation", "test")}
        self.assertGreater(counts["train"], counts["validation"])
        self.assertGreater(counts["train"], counts["test"])

    def test_too_few_sessions_rejected(self):
        with self.assertRaises(ValueError):
            assign_sessions(["a", "b"])


if __name__ == "__main__":
    unittest.main()
