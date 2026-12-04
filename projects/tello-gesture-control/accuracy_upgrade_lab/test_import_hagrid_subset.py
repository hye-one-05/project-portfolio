import tempfile
import unittest
from pathlib import Path

from accuracy_upgrade_lab.import_hagrid_subset import deterministic_sample
from accuracy_upgrade_lab.prepare_dataset import session_source


class ImportHaGRIDSubsetTests(unittest.TestCase):
    def test_sampling_is_deterministic(self):
        paths = [Path(f"image_{index}.jpg") for index in range(20)]
        self.assertEqual(deterministic_sample(paths, 5, 7), deterministic_sample(reversed(paths), 5, 7))

    def test_public_summary_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            (session / "session_summary.json").write_text('{"source":"public_auxiliary"}', encoding="utf-8")
            self.assertEqual(session_source(session), "public_auxiliary")

    def test_missing_summary_defaults_to_local(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(session_source(Path(directory)), "local_capture")


if __name__ == "__main__":
    unittest.main()
