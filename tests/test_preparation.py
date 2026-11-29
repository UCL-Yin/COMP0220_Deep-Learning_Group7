import tempfile
import unittest
from pathlib import Path

from PIL import Image

from crisismmd.common import HUMANITARIAN_MERGE
from crisismmd.prepare import validate_image, overlap_report


class PreparationTests(unittest.TestCase):
    def test_strict_image_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (12, 8), "red").save(root / "valid.jpg")
            (root / "corrupt.jpg").write_bytes(b"not a JPEG")
            self.assertTrue(validate_image(root / "valid.jpg")["valid"])
            self.assertFalse(validate_image(root / "corrupt.jpg")["valid"])
            self.assertEqual(validate_image(root / "missing.jpg")["reason"], "missing_image")

    def test_five_class_mapping_preserves_rare_people(self):
        labels = ["affected_individuals"] * 7 + ["injured_or_dead_people"] * 2 + ["vehicle_damage"]
        mapped = [HUMANITARIAN_MERGE.get(label, label) for label in labels]
        self.assertEqual(mapped.count("affected_individuals"), 9)
        self.assertEqual(mapped[-1], "infrastructure_and_utility_damage")

    def test_overlap_audit_reports_content_duplicates_without_resplitting(self):
        rows = [{"task": "A", "split": split, "tweet_id": split, "image_id": split}
                for split in ("train", "dev", "test")]
        checks = {split: {"valid": True, "sha256": "same-bytes"} for split in ("train", "dev", "test")}
        result = overlap_report(rows, checks)["A"]["train__test"]
        self.assertEqual(result["image_id"]["count"], 0)
        self.assertEqual(result["exact_image_sha256"]["count"], 1)
        self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()
