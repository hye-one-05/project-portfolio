import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from .audit_dataset import audit


LABELS = ("open_palm", "closed_fist", "hover_palm", "point_up", "point_down", "point_left", "point_right", "thumb_left", "thumb_right", "none")


class AuditDatasetTests(unittest.TestCase):
    def config(self):
        return {
            "labels": {str(index): label for index, label in enumerate(LABELS)},
            "minimum_sessions": 3,
            "minimum_images_per_class": 1,
            "minimum_none_ratio": 1.0,
            "minimum_brightness": 0.0,
            "maximum_brightness": 255.0,
            "minimum_blur_score": 0.0,
        }

    def make_dataset(self, root, duplicate_cross_label=False):
        base_image = np.full((40, 60, 3), 120, dtype=np.uint8)
        for session_index in range(3):
            for label_index, label in enumerate(LABELS):
                directory = root / "dataset" / "sessions" / f"session_{session_index}" / label
                directory.mkdir(parents=True, exist_ok=True)
                image = base_image.copy()
                image[:, :, 0] = (80 + label_index * 11 + session_index) % 255
                if duplicate_cross_label and session_index == 0 and label in ("open_palm", "closed_fist"):
                    image = base_image.copy()
                cv2.imwrite(str(directory / "sample.jpg"), image)
        for split_index, split in enumerate(("train", "validation", "test")):
            for label_index, label in enumerate(LABELS):
                directory = root / "dataset" / "prepared" / split / label
                directory.mkdir(parents=True, exist_ok=True)
                image = base_image.copy()
                image[:, :, 1] = (90 + label_index * 9) % 255
                image[:, :, 2] = 40 + split_index * 50
                cv2.imwrite(str(directory / "sample.jpg"), image)

    def test_complete_small_dataset_passes_configured_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_dataset(root)
            report = audit(root, self.config())
            self.assertTrue(report["ready_for_training"])

    def test_cross_label_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_dataset(root, duplicate_cross_label=True)
            report = audit(root, self.config())
            self.assertFalse(report["gates"]["no_exact_cross_label_duplicates"])
            self.assertFalse(report["ready_for_training"])


if __name__ == "__main__":
    unittest.main()
