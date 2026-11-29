import unittest
from crisismmd.part_a import representative_runs


class PartACampaignTests(unittest.TestCase):
    def make_runs(self):
        return [{"model": model, "seed": seed, "validation_macro_f1": [0.8, 0.7, 0.9][seed],
                 "test_macro_f1": [0.1, 0.99, 0.2][seed], "experiment_id": f"{model}_{seed}"}
                for model in ("text_cnn", "image", "fusion_cnn", "fusion_bilstm") for seed in (0, 1, 2)]

    def test_selection_uses_validation_median_not_test_best(self):
        selected = representative_runs(self.make_runs())
        self.assertTrue(all(value.endswith("_0") for value in selected.values()))

    def test_ties_are_broken_deterministically_by_seed(self):
        rows = self.make_runs()
        for row in rows:
            row["validation_macro_f1"] = 0.8
        self.assertTrue(all(value.endswith("_1") for value in representative_runs(list(reversed(rows))).values()))

    def test_missing_seed_prevents_test_phase(self):
        with self.assertRaises(ValueError):
            representative_runs(self.make_runs()[:-1])

    def test_duplicate_seed_does_not_count_as_replication(self):
        rows = self.make_runs()
        rows[-1]["seed"] = 1
        with self.assertRaises(ValueError):
            representative_runs(rows)
