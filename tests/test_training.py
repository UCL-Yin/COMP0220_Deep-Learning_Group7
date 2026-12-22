"""test_training.py - early stopping, metrics, class weights, resampling and experiment IDs
(adapted from Ian's tests/test_training.py: MetricTests and TrainingWeightTests)."""
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from helpers import nb


class EarlyStoppingTests(unittest.TestCase):
    def test_best_validation_epoch_is_kept_and_patience_is_respected(self):
        torch.manual_seed(0)
        n = 64
        images = torch.randn(n, 512)
        labels = (images[:, 0] > 0).long()
        dataset = TensorDataset(torch.zeros(n, nb["MAX_TOKENS"], dtype=torch.long), images, labels)
        model = nb["CrisisClassifier"](None, 2, 0, True, 2, 16, 0.0)

        history, best_epoch, best_f1 = nb["train_model"](model, dataset, dataset, lr=0.01, seed=0,
                                                         num_classes=2, max_epochs=8)
        val_f1 = history["val_macro_f1"]
        self.assertEqual(best_epoch, int(np.argmax(val_f1)) + 1)   # first epoch with the best score
        self.assertEqual(best_f1, max(val_f1))
        if len(val_f1) < 8:                                         # stopped early: exactly PATIENCE epochs later
            self.assertEqual(len(val_f1) - best_epoch, nb["PATIENCE"])


class MetricTests(unittest.TestCase):
    def test_macro_f1_averages_over_all_classes_even_if_some_are_never_seen(self):
        labels = [0, 0, 1, 1]
        self.assertAlmostEqual(nb["macro_f1"](labels, labels, num_classes=2), 1.0)
        self.assertAlmostEqual(nb["macro_f1"](labels, labels, num_classes=5), 2 / 5)

    def test_per_class_scores_and_rare_class_correct_count(self):
        nb["data"] = {"humanitarian": {"num_classes": 5}}
        labels = [0, 0, 1, 2, 3, 4]
        predictions = [0, 4, 1, 2, 3, 4]
        metrics = nb["compute_metrics"](labels, predictions, "humanitarian")
        rare = metrics["per_class"]["affected_individuals"]
        self.assertEqual((rare["support"], rare["correct"]), (2, 1))
        self.assertAlmostEqual(rare["recall"], 0.5)
        self.assertEqual(np.trace(metrics["confusion_matrix"]), 5)
        self.assertNotIn("informative_precision", metrics)   # only for binary tasks


class WeightTests(unittest.TestCase):
    def test_class_weights_come_from_training_counts(self):
        counts = np.array([71, 612, 912, 1279, 3252])   # Part B training counts
        nb["data"] = {"humanitarian": {"class_counts": counts}}
        weights = nb["class_weights_for"]("humanitarian").numpy()
        self.assertEqual(int(np.argmax(weights)), 0)                     # rarest class weighs most
        np.testing.assert_allclose(weights * counts, counts.sum() / 5, rtol=1e-5)   # every class counts equally

    def test_event_and_label_balanced_sampling_weights(self):
        train = pd.DataFrame({"event_name": ["harvey"] * 6 + ["iraq_iran"] * 2,
                              "label": ["informative"] * 3 + ["not_informative"] * 5})
        nb["data"] = {"informative_by_event": {"frames": {"train": train}}}
        for sampler, column in [("event", "event_name"), ("label", "label")]:
            weights = nb["sampling_weights"]({"task": "informative_by_event", "sampler": sampler}).numpy()
            totals = pd.Series(weights).groupby(train[column]).sum()
            np.testing.assert_allclose(totals.to_numpy(), 1.0)          # every group is drawn equally often
        self.assertIsNone(nb["sampling_weights"]({"task": "informative_by_event"}))


class ExperimentIdTests(unittest.TestCase):
    def test_ids_differ_for_every_setting_that_changes_a_run(self):
        base = {"task": "informative", "model": "fusion_cnn", "lr": 0.003, "dropout": 0.1, "hidden": 256,
                "text_size": 100, "loss": "ce"}
        variants = [base, {**base, "loss": "weighted_ce"}, {**base, "depth": 2}, {**base, "sampler": "event"},
                    {**base, "lr": 0.001}]
        ids = [nb["make_experiment_id"](config, 0, "final") for config in variants]
        ids.append(nb["make_experiment_id"](base, 1, "final"))
        self.assertEqual(len(set(ids)), len(ids))


if __name__ == "__main__":
    unittest.main()
