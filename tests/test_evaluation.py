"""Checkpoint-evaluation guards using metadata fixtures, without model execution."""

from copy import deepcopy
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

from crisismmd.common import TASKS, read_json, sha256, write_json, write_jsonl
from crisismmd.dataset import build_vocabulary, save_vocabulary
from crisismmd.evaluate import (
    _saved_majority_probabilities, evaluate_checkpoint, resolve_run_directory,
    validate_checkpoint_identity, validate_evaluation_request,
)


def metadata(directory):
    configuration = {
        "experiment_id": directory.name, "run_type": "final", "task": "A",
        "label_order": TASKS["A"]["labels"], "seed": 0, "epochs": 20,
        "model": "text_cnn", "model_kwargs": {"architecture": "text"},
        "train_examples": 4, "full_train_examples": 4,
        "validation_examples": 2, "full_validation_examples": 2,
    }
    summary = {"experiment_id": directory.name, "run_type": "final", "task": "A", "seed": 0,
               "model": "text_cnn", "selected_epoch": 2, "epochs_completed": 5,
               "validation_macro_f1": 0.6, "test_evaluated": False}
    environment = {"experiment_id": directory.name, "run_type": "final", "run_status": "completed",
                   "part": "A", "model": "text_cnn", "seed": 0}
    return configuration, summary, environment


class RequestGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.directory = self.root / "results/runs/final-0"
        self.directory.mkdir(parents=True)
        # Guard tests never load this placeholder or construct a model.
        (self.directory / "selected_checkpoint.pt").write_bytes(b"guard fixture only")
        self.configuration, self.summary, self.environment = metadata(self.directory)

    def tearDown(self):
        self.temporary.cleanup()

    def test_final_guard_passes_without_test_files_or_checkpoint_loading(self):
        validate_evaluation_request(self.directory, self.configuration, self.summary, self.environment)
        self.assertFalse((self.root / "data").exists())

    def test_debug_exploratory_failed_and_subset_runs_are_rejected(self):
        for run_type in ("debug", "exploratory"):
            changed = {**self.configuration, "run_type": run_type}
            with self.assertRaisesRegex(ValueError, "requires a final"):
                validate_evaluation_request(self.directory, changed, self.summary, self.environment)
        with self.assertRaisesRegex(ValueError, "did not complete"):
            validate_evaluation_request(self.directory, self.configuration, self.summary, {**self.environment, "run_status": "failed"})
        with self.assertRaisesRegex(ValueError, "full-data"):
            validate_evaluation_request(self.directory, {**self.configuration, "train_examples": 2}, self.summary, self.environment)

    def test_existing_scores_require_explicit_rerun_and_reason(self):
        write_json(self.directory / "test_metrics.json", {"macro_f1": 0.7})
        with self.assertRaisesRegex(FileExistsError, "already exist"):
            validate_evaluation_request(self.directory, self.configuration, self.summary, self.environment)
        with self.assertRaisesRegex(ValueError, "requires a nonempty"):
            validate_evaluation_request(self.directory, self.configuration, self.summary, self.environment, rerun=True)
        with self.assertRaisesRegex(ValueError, "explicit --rerun"):
            validate_evaluation_request(self.directory, self.configuration, self.summary, self.environment, reason_for_rerun="check")
        validate_evaluation_request(self.directory, self.configuration, self.summary, self.environment, rerun=True, reason_for_rerun="Planned hardware replication")
        self.assertEqual(read_json(self.directory / "test_metrics.json"), {"macro_f1": 0.7})

    def test_cross_task_or_run_identity_changes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "different coursework tasks"):
            validate_evaluation_request(self.directory, self.configuration, {**self.summary, "task": "B"}, self.environment)
        with self.assertRaisesRegex(ValueError, "different experiment identities"):
            validate_evaluation_request(self.directory, self.configuration, {**self.summary, "experiment_id": "other"}, self.environment)

    def test_absolute_and_relative_run_paths_are_allowed_but_escape_is_rejected(self):
        self.assertEqual(resolve_run_directory(self.root, self.directory), self.directory)
        self.assertEqual(resolve_run_directory(self.root, "results/runs/final-0"), self.directory)
        with self.assertRaisesRegex(ValueError, "inside this project's"):
            resolve_run_directory(self.root, "../outside")


class ArtifactIdentityTests(unittest.TestCase):
    def test_checkpoint_must_match_config_vocabulary_and_selected_epoch(self):
        configuration, summary, _ = metadata(Path("final-0"))
        vocabulary = {"fit_split": "train", "token_to_id": {"<PAD>": 0, "<UNK>": 1}}
        checkpoint = {"configuration": deepcopy(configuration), "model_kwargs": configuration["model_kwargs"],
                      "label_order": configuration["label_order"], "vocabulary": vocabulary,
                      "selected_epoch": 2, "validation_macro_f1": 0.6}
        validate_checkpoint_identity(checkpoint, configuration, summary, vocabulary)
        with self.assertRaisesRegex(ValueError, "validation-selected epoch"):
            validate_checkpoint_identity({**checkpoint, "selected_epoch": 4}, configuration, summary, vocabulary)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            validate_checkpoint_identity({**checkpoint, "configuration": {**configuration, "seed": 1}}, configuration, summary, vocabulary)
        with self.assertRaisesRegex(ValueError, "vocabulary differs"):
            validate_checkpoint_identity({**checkpoint, "vocabulary": {}}, configuration, summary, vocabulary)

    def test_majority_reuses_saved_probabilities_and_rejects_changed_prior(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            configuration = {"label_order": TASKS["A"]["labels"], "class_counts": {"not_informative": 1, "informative": 3}}
            artifact = {"label_order": configuration["label_order"], "training_class_probabilities": [0.25, 0.75], "majority_label": "informative"}
            write_json(directory / "majority_baseline.json", artifact)
            self.assertEqual(_saved_majority_probabilities(directory, configuration), [0.25, 0.75])
            write_json(directory / "majority_baseline.json", {**artifact, "training_class_probabilities": [0.4, 0.6]})
            with self.assertRaisesRegex(ValueError, "original training counts"):
                _saved_majority_probabilities(directory, configuration)


class MajorityEvaluationIntegrationTests(unittest.TestCase):
    def test_saved_baseline_evaluates_without_retraining_and_preserves_reruns(self):
        # This tiny synthetic fixture exercises file/log behavior without any
        # neural network construction, fitting, or access to actual test data.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "results/runs/final-0"
            directory.mkdir(parents=True)
            processed = root / "data/processed/A"
            annotations = root / "data/raw/annotations"
            annotations.mkdir(parents=True)
            labels = TASKS["A"]["labels"]
            rows = {}
            for split, assigned in (("train", [labels[0], labels[1], labels[1]]), ("dev", [labels[1]]), ("test", [labels[0], labels[1]])):
                rows[split] = [{"tweet_id": f"{split}{i}", "image_id": f"{split}{i}_0", "tweet_text": "flood rescue",
                                "task": "A", "split": split, "label": label, "source_row": i}
                               for i, label in enumerate(assigned)]
                write_jsonl(processed / f"{split}.jsonl", rows[split])
                (annotations / f"task_informative_text_img_agreed_lab_{split}.tsv").write_text(f"synthetic {split} source", encoding="utf-8")
            vocabulary = build_vocabulary(rows["train"])
            save_vocabulary(vocabulary, processed / "vocabulary.json")
            write_json(root / "reports/data_audit.json", {
                "tasks": {"A": {split: {"retained_count": len(records), "manifest_sha256": sha256(processed / f"{split}.jsonl")} for split, records in rows.items()}},
                "source_sha256": {path.name: sha256(path) for path in annotations.glob("*.tsv")},
            })
            write_json(root / "configs/environment.json", {})
            configuration, summary, environment = metadata(directory)
            configuration.update({
                "model": "majority", "model_kwargs": {"architecture": "majority"},
                "train_examples": 3, "full_train_examples": 3, "validation_examples": 1, "full_validation_examples": 1,
                "device": "cpu", "threads": 1, "batch_size": 64,
                "train_manifest_sha256": sha256(processed / "train.jsonl"),
                "validation_manifest_sha256": sha256(processed / "dev.jsonl"),
                "vocabulary_sha256": sha256(processed / "vocabulary.json"),
                "class_counts": {labels[0]: 1, labels[1]: 2},
            })
            summary.update(model="majority", selected_epoch=0, epochs_completed=0)
            environment["model"] = "majority"
            for name, value in (("configuration.json", configuration), ("summary.json", summary), ("environment.json", environment)):
                write_json(directory / name, value)
            write_json(directory / "majority_baseline.json", {"label_order": labels, "training_class_probabilities": [1 / 3, 2 / 3], "majority_label": labels[1]})
            args = Namespace(root=root, run_directory=Path("results/runs/final-0"), rerun=False, reason_for_rerun=None,
                             device=None, threads=None, batch_size=None)
            result = evaluate_checkpoint(args)
            self.assertFalse(result["fitting_performed"])
            self.assertAlmostEqual(result["test_macro_f1"], 1 / 3)
            prior_metrics = read_json(directory / "test_metrics.json")
            self.assertTrue(read_json(directory / "summary.json")["test_evaluated"])
            self.assertEqual(read_json(directory / "test_environment.json")["stage"], "evaluation")
            with self.assertRaises(FileExistsError):
                evaluate_checkpoint(args)
            args.rerun = True
            args.reason_for_rerun = "Synthetic test of result preservation"
            repeated = evaluate_checkpoint(args)
            self.assertNotEqual(result["experiment_id"], repeated["experiment_id"])
            preserved = Path(repeated["evaluation_directory"]) / "previous/test_metrics.json"
            self.assertEqual(read_json(preserved), prior_metrics)
            self.assertEqual(read_json(directory / "test_metrics.json"), prior_metrics)
            self.assertFalse((directory / ".test-evaluation-lock").exists())


if __name__ == "__main__":
    unittest.main()
