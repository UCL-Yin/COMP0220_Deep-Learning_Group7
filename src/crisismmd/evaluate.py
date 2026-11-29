"""Evaluate a completed final checkpoint without fitting or retraining.

    python run.py evaluate --root . --run-directory results/runs/EXPERIMENT_ID

Existing test results are preserved. An intentional repeat requires both
--rerun and --reason-for-rerun; previous canonical results are archived.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import TASKS, energy_config, read_json, read_jsonl, sha256, write_json
from .dataset import CrisisDataset, load_vocabulary
from .models import build_model
from .tracking import RunTracker
from .train import (
    _evaluate, _majority_evaluate, _write_predictions, validate_feature_cache,
    validate_manifest_sources, validate_run_options, validate_vocabulary_source,
)


_TEST_OUTPUTS = ("test_predictions.jsonl", "test_metrics.json", "test_environment.json")
_CACHE_IDENTITY = (
    "encoder", "weights", "weights_sha256", "dimension", "dtype", "frozen", "eval_mode",
    "image_audit_sha256", "images", "features_sha256", "index_sha256", "signature",
)


def resolve_run_directory(root: Path, supplied: str | Path) -> Path:
    root = root.resolve()
    supplied = Path(supplied)
    directory = supplied.resolve() if supplied.is_absolute() else (root / supplied).resolve()
    runs = (root / "results/runs").resolve()
    if not directory.is_relative_to(runs) or directory == runs:
        raise ValueError("Run directory must be an existing run inside this project's results/runs directory.")
    if not directory.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {directory}")
    return directory


def validate_evaluation_request(
    directory: Path, configuration: dict[str, Any], summary: dict[str, Any],
    training_environment: dict[str, Any], rerun: bool = False,
    reason_for_rerun: str | None = None,
) -> None:
    """Read-only guard before any test data or checkpoint is opened."""
    if any(record.get("run_type") != "final" for record in (configuration, summary, training_environment)):
        raise ValueError("Checkpoint evaluation requires a final run; debug/exploratory runs cannot access test data.")
    if training_environment.get("run_status") not in {"completed", "early-stopped"}:
        raise ValueError("The original final training run did not complete successfully.")
    if configuration.get("task") not in TASKS:
        raise ValueError("Saved configuration has an unknown coursework task.")
    task = configuration["task"]
    labels = TASKS[task]["labels"]
    if configuration.get("label_order") != labels:
        raise ValueError("Saved class order does not match the coursework task.")
    if any(record.get("experiment_id") != directory.name for record in (configuration, summary, training_environment)):
        raise ValueError("Run directory, configuration, summary, and training log have different experiment identities.")
    if summary.get("task") != task or training_environment.get("part") != task:
        raise ValueError("Training metadata refers to different coursework tasks.")
    for field in ("seed", "model"):
        if any(record.get(field) != configuration.get(field) for record in (summary, training_environment)):
            raise ValueError(f"Saved training {field} identity is inconsistent.")
    validate_run_options("final", configuration["seed"], configuration["epochs"], evaluate_test=True)
    for used, full in (("train_examples", "full_train_examples"), ("validation_examples", "full_validation_examples")):
        if not isinstance(configuration.get(full), int) or configuration[full] < 1 or configuration.get(used) != configuration[full]:
            raise ValueError("Test evaluation requires a full-data final training and validation run.")
    architecture = configuration.get("model_kwargs", {}).get("architecture")
    if architecture not in {"text", "image", "fusion", "majority"}:
        raise ValueError("Saved model architecture is unsupported.")
    if architecture != "majority":
        selected = summary.get("selected_epoch")
        completed = summary.get("epochs_completed")
        if not isinstance(selected, int) or not isinstance(completed, int) or not 1 <= selected <= completed <= configuration["epochs"]:
            raise ValueError("Selected checkpoint epoch is inconsistent with completed training.")
        artifact = directory / "selected_checkpoint.pt"
    else:
        artifact = directory / "majority_baseline.json"
    if not artifact.is_file():
        raise FileNotFoundError(f"Saved final model artifact is missing: {artifact}")
    reason = reason_for_rerun.strip() if reason_for_rerun else ""
    if rerun and not reason:
        raise ValueError("--rerun requires a nonempty --reason-for-rerun.")
    if reason and not rerun:
        raise ValueError("A rerun reason requires the explicit --rerun flag.")
    already_evaluated = bool(summary.get("test_evaluated")) or any((directory / name).exists() for name in _TEST_OUTPUTS)
    if already_evaluated and not rerun:
        raise FileExistsError("Test results already exist; use --rerun with --reason-for-rerun for an intentional repeat.")


def validate_checkpoint_identity(checkpoint: dict[str, Any], configuration: dict[str, Any], summary: dict[str, Any], vocabulary: dict[str, Any]) -> None:
    if checkpoint.get("configuration") != configuration:
        raise ValueError("Checkpoint configuration differs from its saved training configuration.")
    if checkpoint.get("model_kwargs") != configuration["model_kwargs"] or checkpoint.get("label_order") != configuration["label_order"]:
        raise ValueError("Checkpoint model or class order differs from the selected run.")
    if checkpoint.get("vocabulary") != vocabulary:
        raise ValueError("Checkpoint vocabulary differs from the verified training vocabulary.")
    if checkpoint.get("selected_epoch") != summary["selected_epoch"]:
        raise ValueError("Checkpoint is not the validation-selected epoch recorded in the summary.")
    if checkpoint.get("validation_macro_f1") != summary["validation_macro_f1"]:
        raise ValueError("Checkpoint validation score differs from the run summary.")


def _verify_saved_sources(root: Path, configuration: dict[str, Any]):
    task = configuration["task"]
    processed = root / "data/processed" / task
    audit = validate_manifest_sources(root, task, splits=("train", "dev", "test"))
    bindings = (("train.jsonl", "train_manifest_sha256"), ("dev.jsonl", "validation_manifest_sha256"), ("vocabulary.json", "vocabulary_sha256"))
    for filename, key in bindings:
        if sha256(processed / filename) != configuration.get(key):
            raise ValueError(f"Training source changed after checkpoint creation: {filename}.")
    for split, field in (("train", "full_train_examples"), ("dev", "full_validation_examples")):
        if audit["tasks"][task][split]["retained_count"] != configuration[field]:
            raise ValueError("Current data audit differs from the saved final training dataset.")
    vocabulary = load_vocabulary(processed / "vocabulary.json")
    train_rows = read_jsonl(processed / "train.jsonl")
    validate_vocabulary_source(vocabulary, train_rows)
    counts = Counter(row["label"] for row in train_rows)
    if {label: counts[label] for label in configuration["label_order"]} != configuration["class_counts"]:
        raise ValueError("Saved training class counts differ from the verified training manifest.")
    if configuration["model_kwargs"]["architecture"] in {"image", "fusion"}:
        metadata = validate_feature_cache(root)
        recorded = configuration.get("feature_cache_metadata")
        if not isinstance(recorded, dict) or any(metadata.get(key) != recorded.get(key) for key in _CACHE_IDENTITY):
            raise ValueError("Current frozen features differ from the cache used by the selected checkpoint.")
    return audit, vocabulary


def _saved_majority_probabilities(directory: Path, configuration: dict[str, Any]):
    artifact = read_json(directory / "majority_baseline.json")
    labels = configuration["label_order"]
    probabilities = np.asarray(artifact.get("training_class_probabilities"), dtype=float)
    if artifact.get("label_order") != labels or probabilities.shape != (len(labels),):
        raise ValueError("Saved majority baseline has an incompatible class order or probability shape.")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("Saved majority baseline probabilities are invalid.")
    expected = np.asarray([configuration["class_counts"][label] for label in labels], dtype=float)
    expected /= expected.sum()
    if not np.allclose(probabilities, expected, rtol=1e-12, atol=1e-12):
        raise ValueError("Saved majority probabilities do not match the original training counts.")
    if artifact.get("majority_label") != labels[int(np.argmax(probabilities))]:
        raise ValueError("Saved majority label does not match its probabilities.")
    return probabilities.tolist()


@contextmanager
def _evaluation_lock(directory: Path):
    lock = directory / ".test-evaluation-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError("Another evaluation may be using this run. Verify that it has stopped before removing its empty .test-evaluation-lock directory.") from error
    try:
        yield
    finally:
        lock.rmdir()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--reason-for-rerun")
    parser.add_argument("--device", help="Defaults to the original training device.")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--batch-size", type=int)
    return parser


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    directory = resolve_run_directory(root, args.run_directory)
    with _evaluation_lock(directory):
        configuration = read_json(directory / "configuration.json")
        summary = read_json(directory / "summary.json")
        training_environment = read_json(directory / "environment.json")
        validate_evaluation_request(directory, configuration, summary, training_environment, args.rerun, args.reason_for_rerun)
        task = configuration["task"]
        labels = configuration["label_order"]
        architecture = configuration["model_kwargs"]["architecture"]
        image_required = architecture in {"image", "fusion"}
        device_name = args.device if args.device is not None else configuration["device"]
        threads = args.threads if args.threads is not None else configuration.get("threads", 4)
        batch_size = args.batch_size if args.batch_size is not None else configuration["batch_size"]
        if threads < 1 or batch_size < 1:
            raise ValueError("Evaluation threads and batch size must be positive.")
        tracker = RunTracker(root / "logs/environment", {
            "part": task, "task": "binary" if task == "A" else "five-class",
            "model": configuration["model"], "seed": configuration["seed"],
            "run_type": "final", "stage": "evaluation", "device": device_name,
            "batch_size": batch_size, "cache_used": image_required, "checkpoint_used": True,
            "purpose": "Reuse saved final model for test inference; no fitting or retraining",
            "training_experiment_id": configuration["experiment_id"],
            "validation_macro_f1": summary["validation_macro_f1"],
            "reason_for_rerun": args.reason_for_rerun.strip() if args.reason_for_rerun else None,
        }, config=energy_config(root))
        with tracker, ExitStack() as resources:
            evaluation_directory = directory / "test_evaluations" / tracker.record["experiment_id"]
            evaluation_directory.mkdir(parents=True, exist_ok=False)
            audit, vocabulary = _verify_saved_sources(root, configuration)
            artifact = directory / ("majority_baseline.json" if architecture == "majority" else "selected_checkpoint.pt")
            artifact_hash = sha256(artifact)
            if summary.get("evaluated_artifact_sha256") not in (None, artifact_hash):
                raise ValueError("Selected model artifact changed after its previous test evaluation.")
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            device = torch.device(device_name)
            test_rows = read_jsonl(root / "data/processed" / task / "test.jsonl")
            if len(test_rows) != audit["tasks"][task]["test"]["retained_count"] or not test_rows:
                raise ValueError("Test sample count differs from its preparation audit.")
            if any(row.get("task") != task or row.get("split") != "test" for row in test_rows):
                raise ValueError("Test manifest includes rows from another task or split.")
            tracker.update(examples_processed=len(test_rows), dataset_fraction=1.0, model_artifact_sha256=artifact_hash)
            if architecture == "majority":
                prior = _saved_majority_probabilities(directory, configuration)
                metrics, probabilities, indices = _majority_evaluate(test_rows, prior, labels)
            else:
                checkpoint = torch.load(artifact, map_location="cpu", weights_only=True)
                validate_checkpoint_identity(checkpoint, configuration, summary, vocabulary)
                model = build_model(**configuration["model_kwargs"])
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model.to(device)
                model.requires_grad_(False)
                cache = root / "data/cache/resnet18"
                dataset = resources.enter_context(CrisisDataset(
                    test_rows, vocabulary, labels,
                    features_path=cache / "features.npy" if image_required else None,
                    feature_index_path=cache / "index.json" if image_required else None,
                    max_length=configuration["defaults"]["max_length"], require_images=image_required,
                ))
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=configuration["defaults"].get("num_workers", 0))
                metrics, probabilities, indices = _evaluate(model, loader, device, labels)
            _write_predictions(evaluation_directory / "test_predictions.jsonl", test_rows, probabilities, indices, labels)
            write_json(evaluation_directory / "test_metrics.json", metrics)
            write_json(evaluation_directory / "evaluation_configuration.json", {
                "training_experiment_id": configuration["experiment_id"],
                "evaluation_experiment_id": tracker.record["experiment_id"],
                "model_artifact_sha256": artifact_hash,
                "test_manifest_sha256": sha256(root / "data/processed" / task / "test.jsonl"),
                "device": device_name, "threads": threads, "batch_size": batch_size,
                "reason_for_rerun": args.reason_for_rerun, "fitting_performed": False,
            })
            # Save all previous canonical outputs before an explicit repeat.
            previous_names = [name for name in _TEST_OUTPUTS if (directory / name).exists()]
            if previous_names or summary.get("test_evaluated"):
                previous_directory = evaluation_directory / "previous"
                previous_directory.mkdir()
                for name in previous_names + ["summary.json"]:
                    shutil.copy2(directory / name, previous_directory / name)
            tracker.update(test_macro_f1=metrics["macro_f1"])
        write_json(evaluation_directory / "test_environment.json", tracker.record)
        # Promote only a successful, logged evaluation to the canonical results.
        for name in _TEST_OUTPUTS:
            shutil.copy2(evaluation_directory / name, directory / name)
        summary.update({
            "test_evaluated": True, "test_macro_f1": metrics["macro_f1"],
            "test_runtime_seconds": tracker.record["runtime_seconds"],
            "test_experiment_id": tracker.record["experiment_id"],
            "test_evaluation_directory": str(evaluation_directory),
            "evaluated_artifact_sha256": artifact_hash,
        })
        write_json(directory / "summary.json", summary)
        return {
            "run_directory": str(directory), "evaluation_directory": str(evaluation_directory),
            "training_experiment_id": configuration["experiment_id"],
            "experiment_id": tracker.record["experiment_id"], "fitting_performed": False,
            "test_macro_f1": metrics["macro_f1"], "runtime_seconds": tracker.record["runtime_seconds"],
            "energy_kwh": tracker.record["energy_kwh"], "emissions_kgco2e": tracker.record["emissions_kgco2e"],
        }


def main() -> None:
    result = evaluate_checkpoint(build_parser().parse_args())
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
