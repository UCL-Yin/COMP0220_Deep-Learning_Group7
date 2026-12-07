"""Part C1 masks and modality dropout, and the Part C2 event split."""
import unittest

import numpy as np
import torch

from helpers import nb


class MaskTests(unittest.TestCase):
    def setUp(self):
        ids = [(str(1000 + i), f"{1000 + i}_0") for i in range(2000)]
        nb["c1_mask_numbers"] = {"test": np.array([nb["mask_number"]("test", t, i) for t, i in ids])}

    def test_mask_numbers_are_fixed_and_in_range(self):
        self.assertEqual(nb["mask_number"]("test", "1", "1_0"), nb["mask_number"]("test", "1", "1_0"))
        self.assertNotEqual(nb["mask_number"]("test", "1", "1_0"), nb["mask_number"]("dev", "1", "1_0"))
        numbers = nb["c1_mask_numbers"]["test"]
        self.assertTrue(((numbers >= 0) & (numbers < 1)).all())

    def test_masks_are_nested_and_remove_one_input_only(self):
        availability = nb["availability"]
        self.assertTrue((availability("test", "complete") == 1).all())
        missing_25 = availability("test", "image_25")[:, 1] == 0
        missing_50 = availability("test", "image_50")[:, 1] == 0
        self.assertFalse((missing_25 & ~missing_50).any())               # 25% pairs are inside the 50% pairs
        self.assertTrue((availability("test", "image_50")[:, 0] == 1).all())   # text untouched
        self.assertTrue(torch.equal(missing_50, availability("test", "text_50")[:, 0] == 0))  # same pairs
        self.assertAlmostEqual(missing_25.float().mean().item(), 0.25, delta=0.03)
        self.assertAlmostEqual(missing_50.float().mean().item(), 0.50, delta=0.03)


class ModalityDropoutTests(unittest.TestCase):
    def test_never_drops_both_inputs_and_drops_each_at_rate_p(self):
        available = nb["dropout_availability"](20000, 0.2, torch.Generator().manual_seed(0))
        self.assertTrue((available.sum(dim=1) >= 1).all())
        self.assertAlmostEqual((available[:, 0] == 0).float().mean().item(), 0.2, delta=0.01)
        self.assertAlmostEqual((available[:, 1] == 0).float().mean().item(), 0.2, delta=0.01)


class EventSplitTests(unittest.TestCase):
    def test_events_are_disjoint_and_mexico_is_only_in_test(self):
        events = nb["C2_EVENTS"]
        all_events = events["train"] + events["dev"] + events["test"]
        self.assertEqual(len(all_events), len(set(all_events)))
        self.assertEqual(events["test"], ["mexico_earthquake"])
        self.assertEqual(events["dev"], ["california_wildfires"])

    def test_retweets_and_links_do_not_hide_copies(self):
        comparable = nb["comparable_text"]
        self.assertEqual(comparable("RT @user: Help NOW https://t.co/x"), comparable("help now"))


if __name__ == "__main__":
    unittest.main()
