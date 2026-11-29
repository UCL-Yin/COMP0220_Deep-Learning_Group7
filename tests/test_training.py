"""Evaluation safeguards and training-only balancing, without training models."""

import unittest
import tempfile
from pathlib import Path

import numpy as np

from crisismmd.common import sha256, write_json
from crisismmd.dataset import build_vocabulary

from crisismmd.train import (
    classification_metrics, select_subset, training_class_weights, validate_run_options,
    validate_feature_cache, validate_manifest_sources, validate_vocabulary_source,
)


class EvaluationGuardTests(unittest.TestCase):
    def test_test_access_requires_full_final_run(self):
        for run_type in ("debug", "exploratory"):
            with self.assertRaisesRegex(ValueError, "only for final"):
                validate_run_options(run_type, 0, 1, evaluate_test=True)
        for train_limit, validation_limit in ((8, None), (None, 8), (8, 8)):
            with self.assertRaisesRegex(ValueError, "cannot use"):
                validate_run_options("final", 0, 20, train_limit, validation_limit, True)
        with self.assertRaisesRegex(ValueError, "seeds 0, 1, and 2"):
            validate_run_options("final", 7, 20, evaluate_test=True)
        for seed in (0, 1, 2):
            validate_run_options("final", seed, 20, evaluate_test=True)

    def test_budget_is_capped_and_limits_must_be_positive(self):
        for epochs in (0, 21):
            with self.assertRaisesRegex(ValueError, "between 1 and 20"):
                validate_run_options("debug", 0, epochs)
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_run_options("debug", 0, 1, train_limit=0)


class MetricTests(unittest.TestCase):
    def test_macro_f1_includes_all_five_classes_even_if_subset_missing_classes(self):
        metrics = classification_metrics([0, 0], [0, 0], ["a", "b", "c", "d", "e"])
        self.assertAlmostEqual(metrics["macro_f1"], 0.2)
        self.assertAlmostEqual(metrics["weighted_f1"], 1.0)
        self.assertEqual(len(metrics["confusion_matrix"]), 5)
        self.assertEqual(metrics["per_class"]["a"]["correct"], 2)
        self.assertEqual(metrics["per_class"]["e"]["support"], 0)

    def test_precision_recall_and_rare_class_correct_counts(self):
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["affected_individuals", "other"])
        rare = metrics["per_class"]["affected_individuals"]
        self.assertEqual(rare["correct"], 1)
        self.assertEqual(rare["support"], 2)
        self.assertAlmostEqual(rare["precision"], 1.0)
        self.assertAlmostEqual(rare["recall"], 0.5)
        self.assertAlmostEqual(rare["f1"], 2 / 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)


class TrainingWeightTests(unittest.TestCase):
    def test_balanced_loss_uses_training_counts(self):
        rows = [{"label": label, "split": "train"} for label in ["a", "a", "a", "b"]]
        weights = training_class_weights(rows, ["a", "b"])
        self.assertAlmostEqual(weights[0], 2 / 3)
        self.assertAlmostEqual(weights[1], 2)
        rows.append({"label": "b", "split": "dev"})
        with self.assertRaisesRegex(ValueError, "training rows only"):
            training_class_weights(rows, ["a", "b"])

    def test_absent_training_class_has_finite_zero_weight(self):
        self.assertEqual(training_class_weights([{"label": "a", "split": "train"}], ["a", "b"]), [0.5, 0.0])

    def test_pilot_subsets_are_reproducible_without_changing_official_order(self):
        rows = [{"source_row": i} for i in range(100)]
        chosen = select_subset(rows, 10, 0)
        self.assertEqual(chosen, select_subset(rows, 10, 0))
        self.assertNotEqual(chosen, select_subset(rows, 10, 1))
        indices = [row["source_row"] for row in chosen]
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(len(set(indices)), 10)


class IntegrityTests(unittest.TestCase):
    def test_vocabulary_from_another_training_manifest_is_rejected(self):
        rows = [{"tweet_id": "123", "image_id": "123_0", "tweet_text": "flood", "split": "train"}]
        vocabulary = build_vocabulary(rows)
        validate_vocabulary_source(vocabulary, rows)
        changed = [{**rows[0], "tweet_text": "different task vocabulary"}]
        with self.assertRaisesRegex(ValueError, "exact training manifest"):
            validate_vocabulary_source(vocabulary, changed)

    def test_training_refuses_incomplete_or_changed_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "data/cache/resnet18"
            cache.mkdir(parents=True)
            audit = root / "data/processed/image_audit.json"
            write_json(audit, {"img-a": {"valid": True}})
            write_json(cache / "index.json", {"img-a": 0})
            np.save(cache / "features.npy", np.zeros((1, 512), dtype=np.float32))
            metadata = {"status": "complete", "encoder": "resnet18", "weights": "IMAGENET1K_V1",
                        "dimension": 512, "dtype": "float32", "frozen": True, "eval_mode": True,
                        "images": 1, "completed_images": 1, "image_audit_sha256": sha256(audit),
                        "index_sha256": sha256(cache / "index.json"), "features_sha256": sha256(cache / "features.npy")}
            write_json(cache / "metadata.json", metadata)
            self.assertEqual(validate_feature_cache(root)["images"], 1)
            write_json(cache / "metadata.json", {**metadata, "status": "incomplete"})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                validate_feature_cache(root)
            write_json(cache / "metadata.json", metadata)
            write_json(cache / "index.json", {"img-b": 0})
            with self.assertRaisesRegex(ValueError, "checksum mismatch: index"):
                validate_feature_cache(root)
            write_json(cache / "index.json", {"img-a": 0})
            np.save(cache / "features.npy", np.ones((1, 512), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "checksum mismatch: features"):
                validate_feature_cache(root)

    def test_manifest_changes_are_rejected_without_reading_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "data/processed/A/train.jsonl"
            source = root / "data/raw/annotations/task_informative_text_img_agreed_lab_train.tsv"
            manifest.parent.mkdir(parents=True)
            source.parent.mkdir(parents=True)
            manifest.write_text("{}\n", encoding="utf-8")
            source.write_text("official-source", encoding="utf-8")
            write_json(root / "reports/data_audit.json", {
                "tasks": {"A": {"train": {"manifest_sha256": sha256(manifest)}}},
                "source_sha256": {source.name: sha256(source)},
            })
            validate_manifest_sources(root, "A", splits=("train",))
            manifest.write_text('{"changed": true}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                validate_manifest_sources(root, "A", splits=("train",))


if __name__ == "__main__":
    unittest.main()
