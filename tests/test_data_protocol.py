"""The data matches docs/DATA_PROTOCOL.md (adapted from Ian's tests/test_preparation.py).
Skipped when the data has not been downloaded yet."""
import unittest

from helpers import ROOT, nb

DATA_PRESENT = (ROOT / "data/raw/crisismmd_datasplit_agreed_label").exists()


@unittest.skipUnless(DATA_PRESENT, "data not downloaded (run the notebook first)")
class DataProtocolTests(unittest.TestCase):
    def setUp(self):
        nb["SPLIT_DIR"] = ROOT / "data/raw/crisismmd_datasplit_agreed_label"

    def test_split_files_match_the_pinned_files(self):
        import verify_data
        verify_data.SPLIT_DIR = ROOT / "data/raw/crisismmd_datasplit_agreed_label"
        verify_data.IMAGE_ROOT = ROOT / "data/raw/CrisisMMD_v2.0"
        verify_data.main()   # raises SystemExit if anything differs

    def test_ids_stay_strings(self):
        frame = nb["load_split"]("informative", "train")
        self.assertTrue(all(isinstance(value, str) for value in frame["tweet_id"].head(100)))
        self.assertTrue(all(isinstance(value, str) for value in frame["image_id"].head(100)))

    def test_labels_are_the_expected_classes(self):
        for task in nb["TASKS"]:
            for split in nb["SPLITS"]:
                labels = set(nb["load_split"](task, split)["label"])
                self.assertEqual(labels, set(nb["LABEL_NAMES"][task]), f"{task} {split}")

    def test_event_split_sizes_match_the_brief(self):
        import pandas as pd
        pairs = pd.concat([nb["load_split"]("informative", split) for split in nb["SPLITS"]])
        sizes = {split: int(pairs["event_name"].isin(events).sum()) for split, events in nb["C2_EVENTS"].items()}
        self.assertEqual(sizes, {"train": 10399, "dev": 1195, "test": 1114})


if __name__ == "__main__":
    unittest.main()
