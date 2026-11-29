"""Reproducible training/validation with explicit opt-in final test evaluation.

Examples::

    python -m crisismmd.train --root . --task A --architecture fusion --seed 0
    python -m crisismmd.train --root . --task B --architecture fusion --loss weighted

Debug runs never read test manifests. Test evaluation requires --run-type final,
one of the required seeds, no subset limits, and the explicit --evaluate-test flag.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import TASKS, energy_config, read_json, read_jsonl, sha256, write_json, write_jsonl
from .dataset import CrisisDataset, load_vocabulary
from .models import build_model, count_trainable_parameters
from .tracking import RunTracker


def validate_run_options(
    run_type: str, seed: int, epochs: int,
    train_limit: int | None = None, validation_limit: int | None = None,
    evaluate_test: bool = False,
) -> None:
    if run_type not in {"debug", "exploratory", "final"}:
        raise ValueError("run_type must be debug, exploratory, or final; failures are recorded automatically.")
    if not 1 <= epochs <= 20:
        raise ValueError("Coursework training requires between 1 and 20 epochs.")
    if seed < 0 or seed > 2**32 - 1:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    if any(limit is not None and limit < 1 for limit in (train_limit, validation_limit)):
        raise ValueError("Subset limits must be positive when supplied.")
    if run_type == "final":
        if seed not in (0, 1, 2):
            raise ValueError("Final comparisons must use seeds 0, 1, and 2.")
        if train_limit is not None or validation_limit is not None:
            raise ValueError("Final comparisons cannot use train or validation subset limits.")
    if evaluate_test and run_type != "final":
        raise ValueError("Test evaluation is allowed only for final runs.")


def classification_metrics(y_true, y_pred, label_names: Sequence[str]) -> dict[str, Any]:
    """Compute macro-F1 over ALL task classes, including absent subset classes."""
    truth = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    count = len(label_names)
    if truth.ndim != 1 or predicted.shape != truth.shape or truth.size == 0:
        raise ValueError("Metrics require equally sized nonempty one-dimensional predictions and targets.")
    if count < 2 or len(set(label_names)) != count:
        raise ValueError("At least two unique task labels are required.")
    if np.any(truth < 0) or np.any(truth >= count) or np.any(predicted < 0) or np.any(predicted >= count):
        raise ValueError("Targets and predictions must use the configured task label IDs.")
    matrix = np.bincount(truth * count + predicted, minlength=count * count).reshape(count, count)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    precision = np.divide(true_positive, predicted_count, out=np.zeros(count, dtype=float), where=predicted_count > 0)
    recall = np.divide(true_positive, support, out=np.zeros(count, dtype=float), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(count, dtype=float), where=precision + recall > 0)
    return {
        "examples": int(truth.size),
        "accuracy": float(true_positive.sum() / truth.size),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.dot(f1, support) / truth.size),
        "label_order": list(label_names),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i]), "correct": int(true_positive[i])}
            for i, label in enumerate(label_names)
        },
    }


def training_class_weights(train_rows: Sequence[dict[str, Any]], label_names: Sequence[str]) -> list[float]:
    """Balanced CE weights N/(C*n_c), fitted on actual training rows only.

    An absent training class gets weight zero. Its validation/test score still
    contributes to macro-F1. This case is explicit in the saved class counts.
    """
    if not train_rows:
        raise ValueError("Cannot compute loss weights without training examples.")
    if len(label_names) < 2:
        raise ValueError("At least two classes are required.")
    counts = Counter()
    for row in train_rows:
        if row.get("split", "train") != "train":
            raise ValueError("Loss weights must use training rows only.")
        if row["label"] not in label_names:
            raise ValueError(f"Unknown training label: {row['label']}")
        counts[row["label"]] += 1
    return [len(train_rows) / (len(label_names) * counts[label]) if counts[label] else 0.0 for label in label_names]


def select_subset(rows: Sequence[dict[str, Any]], limit: int | None, seed: int) -> list[dict[str, Any]]:
    """Sample without replacement, retaining official order within the subset."""
    if limit is None or limit >= len(rows):
        return list(rows)
    positions = sorted(np.random.default_rng(seed).choice(len(rows), size=limit, replace=False).tolist())
    return [rows[position] for position in positions]


def validate_manifest_sources(root: Path, task: str, splits=("train", "dev")) -> dict[str, Any]:
    """Refuse modified prepared manifests or official TSVs after the audit.

    Test files are not opened or hashed during development; final test access
    verifies that split separately after model selection is complete.
    """
    audit = read_json(root / "reports/data_audit.json")
    for split in splits:
        expected = audit["tasks"][task][split]
        manifest = root / "data/processed" / task / f"{split}.jsonl"
        if sha256(manifest) != expected["manifest_sha256"]:
            raise ValueError(f"Prepared {task}/{split} manifest changed since the data audit.")
        original_name = f"task_{TASKS[task]['source']}_text_img_agreed_lab_{split}.tsv"
        original = root / "data/raw/annotations" / original_name
        if sha256(original) != audit["source_sha256"][original_name]:
            raise ValueError(f"Official source TSV changed since the data audit: {original_name}")
    return audit


def validate_feature_cache(root: Path) -> dict[str, Any]:
    """Validate completion, provenance, hashes, shape, and ID-to-row mapping."""
    cache = root / "data/cache/resnet18"
    metadata = read_json(cache / "metadata.json")
    required = {"status": "complete", "encoder": "resnet18", "weights": "IMAGENET1K_V1",
                "dimension": 512, "dtype": "float32", "frozen": True, "eval_mode": True}
    for name, expected in required.items():
        if metadata.get(name) != expected:
            raise ValueError(f"Frozen feature cache is incomplete or incompatible: {name}={metadata.get(name)!r}.")
    for filename, key in (("index.json", "index_sha256"), ("features.npy", "features_sha256")):
        if sha256(cache / filename) != metadata.get(key):
            raise ValueError(f"Feature cache checksum mismatch: {filename}.")
    audit_path = root / "data/processed/image_audit.json"
    if sha256(audit_path) != metadata.get("image_audit_sha256"):
        raise ValueError("Image audit changed since frozen feature extraction.")
    image_audit = read_json(audit_path)
    index = read_json(cache / "index.json")
    images = metadata.get("images")
    if not isinstance(images, int) or images < 1 or metadata.get("completed_images") != images:
        raise ValueError("Feature cache completion count is inconsistent.")
    if set(index) != {image_id for image_id, item in image_audit.items() if item["valid"]}:
        raise ValueError("Feature cache IDs do not match the valid image audit.")
    if any(isinstance(position, bool) or not isinstance(position, int) for position in index.values()):
        raise ValueError("Feature cache row indices must be integers.")
    if len(index) != images or sorted(index.values()) != list(range(images)):
        raise ValueError("Feature cache index must map every image to a unique contiguous row.")
    features = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    try:
        if features.shape != (images, 512) or features.dtype != np.float32:
            raise ValueError("Feature cache matrix shape/dtype is inconsistent with its metadata.")
    finally:
        mmap = getattr(features, "_mmap", None)
        if mmap is not None:
            mmap.close()
    return metadata


def validate_vocabulary_source(vocabulary: dict[str, Any], train_rows: Sequence[dict[str, Any]]) -> None:
    """Check the vocabulary was fitted to this exact official training manifest."""
    fingerprint = hashlib.sha256()
    for row in train_rows:
        fingerprint.update(json.dumps(
            [row.get("tweet_id"), row.get("image_id"), str(row["tweet_text"])],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8") + b"\n")
    if vocabulary.get("fit_examples") != len(train_rows) or vocabulary.get("training_rows_sha256") != fingerprint.hexdigest():
        raise ValueError("Vocabulary was not fitted to this exact training manifest; rerun data preparation.")


def _device_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def _evaluate(model, loader, device: torch.device, label_names: Sequence[str]):
    model.eval()
    targets, probabilities, indices = [], [], []
    with torch.inference_mode():
        for batch in loader:
            moved = _device_batch(batch, device)
            output = model.forward_batch(moved)
            probabilities.extend(torch.softmax(output, dim=1).cpu().tolist())
            targets.extend(batch["labels"].tolist())
            indices.extend(batch["index"].tolist())
    predicted = np.argmax(np.asarray(probabilities), axis=1)
    return classification_metrics(targets, predicted, label_names), probabilities, indices


def _write_predictions(path: Path, rows, probabilities, indices, label_names) -> None:
    output = []
    for probability, index in zip(probabilities, indices):
        row = rows[index]
        predicted_id = int(np.argmax(probability))
        output.append({
            "tweet_id": row["tweet_id"], "image_id": row["image_id"],
            "task": row.get("task"), "split": row.get("split"),
            "source_row": row.get("source_row"), "true_label": row["label"],
            "predicted_label": label_names[predicted_id],
            "probabilities": {label: float(value) for label, value in zip(label_names, probability)},
        })
    write_jsonl(path, output)


def _majority_evaluate(rows, probabilities, label_names):
    label_to_id = {label: index for index, label in enumerate(label_names)}
    predicted = int(np.argmax(probabilities))
    metrics = classification_metrics(
        [label_to_id[row["label"]] for row in rows], [predicted] * len(rows), label_names,
    )
    return metrics, [list(probabilities) for _ in rows], list(range(len(rows)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--architecture", choices=("text", "image", "fusion", "majority"), default="fusion")
    parser.add_argument("--text-encoder", choices=("cnn", "bilstm"), default="cnn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss", choices=("ce", "weighted"), default="ce")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--run-type", choices=("debug", "exploratory", "final"), default="exploratory")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--reason-for-rerun")
    return parser


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    defaults = read_json(root / "configs/default.json")
    options = {
        "epochs": args.epochs if args.epochs is not None else defaults["max_epochs"],
        "batch_size": args.batch_size if args.batch_size is not None else defaults["batch_size"],
        "learning_rate": args.learning_rate if args.learning_rate is not None else defaults["learning_rate"],
        "patience": args.patience if args.patience is not None else defaults["patience"],
        "device": args.device if args.device is not None else defaults.get("device", "cpu"),
        "threads": args.threads if args.threads is not None else defaults.get("threads", 4),
    }
    validate_run_options(args.run_type, args.seed, options["epochs"], args.train_limit, args.validation_limit, args.evaluate_test)
    if options["batch_size"] < 1 or options["patience"] < 1 or options["threads"] < 1 or options["learning_rate"] <= 0:
        raise ValueError("Batch size, patience, threads, and learning rate must be positive.")
    if args.architecture == "majority" and args.loss != "ce":
        raise ValueError("The majority baseline does not optimize a weighted loss.")
    if defaults["embedding_dim"] != 128 or defaults["image_feature_dim"] != 512:
        raise ValueError("Coursework requires 128-dimensional embeddings and 512-dimensional image features.")
    labels = TASKS[args.task]["labels"]
    processed = root / "data/processed" / args.task
    cache = root / "data/cache/resnet18"
    image_required = args.architecture in {"image", "fusion"}
    model_name = args.architecture if args.architecture in {"image", "majority"} else f"{args.architecture}_{args.text_encoder}"
    if args.loss == "weighted":
        model_name += "_weighted"
    tracker = RunTracker(root / "logs/environment", {
        "part": args.task, "task": "binary" if args.task == "A" else "five-class",
        "model": model_name, "seed": args.seed, "run_type": args.run_type,
        "stage": "final_training" if args.run_type == "final" else "development",
        "purpose": "model training and validation selection" if args.architecture != "majority" else "majority-class validation baseline",
        "batch_size": options["batch_size"], "device": options["device"],
        "cache_used": image_required, "reason_for_rerun": args.reason_for_rerun,
        "measurement_boundary": "setup, training, validation selection, checkpoint and prediction saving; excludes optional separately logged test evaluation",
    }, config=energy_config(root))
    with tracker, ExitStack() as datasets:
        run_directory = root / "results/runs" / tracker.record["experiment_id"]
        run_directory.mkdir(parents=True, exist_ok=False)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(options["threads"])
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        device = torch.device(options["device"])
        source_audit = validate_manifest_sources(root, args.task)
        cache_metadata = validate_feature_cache(root) if image_required else None
        full_train = read_jsonl(processed / "train.jsonl")
        full_validation = read_jsonl(processed / "dev.jsonl")
        for split, rows in (("train", full_train), ("dev", full_validation)):
            if len(rows) != source_audit["tasks"][args.task][split]["retained_count"]:
                raise ValueError(f"Prepared {args.task}/{split} sample count differs from its audit.")
            if any(row.get("task") != args.task or row.get("split") != split for row in rows):
                raise ValueError(f"Prepared manifest contains examples from another task or split: {args.task}/{split}.")
        train_rows = select_subset(full_train, args.train_limit, args.seed)
        validation_rows = select_subset(full_validation, args.validation_limit, args.seed + 1000)
        if not train_rows or not validation_rows:
            raise ValueError("Training and validation manifests must both contain valid examples.")
        tracker.update(examples_processed=len(train_rows), dataset_fraction=len(train_rows) / len(full_train))
        vocabulary = load_vocabulary(processed / "vocabulary.json")
        validate_vocabulary_source(vocabulary, full_train)
        model_kwargs = {
            "architecture": args.architecture, "text_encoder": args.text_encoder,
            "vocab_size": len(vocabulary["token_to_id"]), "num_classes": len(labels),
            "embedding_dim": defaults["embedding_dim"], "text_feature_dim": defaults["text_feature_dim"],
            "image_feature_dim": defaults["image_feature_dim"], "dropout": defaults["dropout"],
        }
        configuration = {
            "schema_version": 1, "experiment_id": tracker.record["experiment_id"],
            "task": args.task, "model": model_name, "seed": args.seed, "loss": args.loss,
            "run_type": args.run_type, **options, "defaults": defaults,
            "model_kwargs": model_kwargs, "label_order": labels,
            "train_examples": len(train_rows), "validation_examples": len(validation_rows),
            "full_train_examples": len(full_train), "full_validation_examples": len(full_validation),
            "train_manifest_sha256": sha256(processed / "train.jsonl"),
            "validation_manifest_sha256": sha256(processed / "dev.jsonl"),
            "vocabulary_sha256": sha256(processed / "vocabulary.json"),
            "feature_cache_metadata": cache_metadata,
            "class_counts": {label: sum(row["label"] == label for row in train_rows) for label in labels},
            "class_weights": training_class_weights(train_rows, labels) if args.loss == "weighted" else None,
            "class_weight_missing_class_policy": "zero weight; class remains included in macro-F1",
            "validation_selection": "highest validation macro-F1, earliest epoch breaks ties",
            "test_evaluation_requested": bool(args.evaluate_test),
            "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        }
        write_json(run_directory / "configuration.json", configuration)
        for split_name, selected_rows in (("train", train_rows), ("dev", validation_rows)):
            write_jsonl(run_directory / f"{split_name}_selection.jsonl", [
                {key: row.get(key) for key in ("tweet_id", "image_id", "source_row", "split", "task")}
                for row in selected_rows
            ])
        history = []
        training_seconds = 0.0
        validation_seconds = 0.0
        best_score, selected_epoch, stale_epochs = -1.0, 0, 0
        model = None
        majority_probabilities = None
        if args.architecture == "majority":
            began = time.perf_counter()
            counts = np.asarray([configuration["class_counts"][label] for label in labels], dtype=float)
            majority_probabilities = (counts / counts.sum()).tolist()
            training_seconds = time.perf_counter() - began
            began = time.perf_counter()
            best_metrics, best_probabilities, best_indices = _majority_evaluate(validation_rows, majority_probabilities, labels)
            validation_seconds = time.perf_counter() - began
            trainable_parameters = 0
            write_json(run_directory / "majority_baseline.json", {
                "label_order": labels, "training_class_probabilities": majority_probabilities,
                "majority_label": labels[int(np.argmax(majority_probabilities))],
            })
        else:
            dataset_options = {
                "vocabulary": vocabulary, "label_names": labels,
                "max_length": defaults["max_length"], "require_images": image_required,
                "features_path": cache / "features.npy" if image_required else None,
                "feature_index_path": cache / "index.json" if image_required else None,
            }
            train_data = datasets.enter_context(CrisisDataset(train_rows, **dataset_options))
            validation_data = datasets.enter_context(CrisisDataset(validation_rows, **dataset_options))
            generator = torch.Generator().manual_seed(args.seed)
            loader_options = {"batch_size": options["batch_size"], "num_workers": defaults.get("num_workers", 0)}
            train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
            validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)
            model = build_model(**model_kwargs).to(device)
            trainable_parameters = count_trainable_parameters(model)
            weights = None if configuration["class_weights"] is None else torch.tensor(configuration["class_weights"], dtype=torch.float32, device=device)
            criterion = nn.CrossEntropyLoss(weight=weights)
            optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
            best_metrics, best_probabilities, best_indices = None, None, None
            for epoch in range(1, options["epochs"] + 1):
                model.train()
                began = time.perf_counter()
                loss_numerator, loss_denominator = 0.0, 0.0
                for batch in train_loader:
                    moved = _device_batch(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model.forward_batch(moved)
                    loss = criterion(logits, moved["labels"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Training loss became nonfinite.")
                    loss.backward()
                    optimizer.step()
                    denominator = float(len(batch["labels"])) if weights is None else float(weights[moved["labels"]].sum().item())
                    loss_numerator += float(loss.item()) * denominator
                    loss_denominator += denominator
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                epoch_training_seconds = time.perf_counter() - began
                training_seconds += epoch_training_seconds
                began = time.perf_counter()
                metrics, probabilities, indices = _evaluate(model, validation_loader, device, labels)
                epoch_validation_seconds = time.perf_counter() - began
                validation_seconds += epoch_validation_seconds
                improved = metrics["macro_f1"] > best_score
                history.append({
                    "epoch": epoch, "training_loss": loss_numerator / loss_denominator,
                    "validation_macro_f1": metrics["macro_f1"], "validation_accuracy": metrics["accuracy"],
                    "training_seconds": epoch_training_seconds, "validation_seconds": epoch_validation_seconds,
                    "selected_at_epoch": improved,
                })
                if improved:
                    best_score = metrics["macro_f1"]
                    selected_epoch, stale_epochs = epoch, 0
                    best_metrics, best_probabilities, best_indices = metrics, probabilities, indices
                    checkpoint = {
                        "schema_version": 1, "model_kwargs": model_kwargs, "label_order": labels,
                        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                        "selected_epoch": selected_epoch, "validation_macro_f1": best_score,
                        "vocabulary": vocabulary, "configuration": configuration,
                    }
                    temporary = run_directory / "selected_checkpoint.pt.tmp"
                    torch.save(checkpoint, temporary)
                    temporary.replace(run_directory / "selected_checkpoint.pt")
                else:
                    stale_epochs += 1
                write_json(run_directory / "history.json", history)
                tracker.update(epochs_completed=epoch, validation_macro_f1=best_score, selected_epoch=selected_epoch)
                if stale_epochs >= options["patience"]:
                    tracker.update(run_status="early-stopped")
                    break
        tracker.update(validation_macro_f1=best_metrics["macro_f1"], trainable_parameters=trainable_parameters)
        _write_predictions(run_directory / "validation_predictions.jsonl", validation_rows, best_probabilities, best_indices, labels)
        write_json(run_directory / "validation_metrics.json", best_metrics)
        write_json(run_directory / "history.json", history)
        result = {
            "experiment_id": tracker.record["experiment_id"], "run_directory": str(run_directory),
            "task": args.task, "model": model_name, "seed": args.seed, "run_type": args.run_type,
            "selected_epoch": selected_epoch, "epochs_completed": len(history),
            "trainable_parameters": trainable_parameters,
            "training_seconds": training_seconds, "validation_seconds": validation_seconds,
            "epoch_training_seconds": [item["training_seconds"] for item in history],
            "epoch_validation_seconds": [item["validation_seconds"] for item in history],
            "validation_macro_f1": best_metrics["macro_f1"], "test_evaluated": False,
        }
        write_json(run_directory / "summary.json", result)
    result["runtime_seconds"] = tracker.record["runtime_seconds"]
    result["environment"] = {key: tracker.record.get(key) for key in (
        "energy_kwh", "energy_kwh_low", "energy_kwh_high", "emissions_kgco2e", "measurement_method", "measurement_status",
    )}
    write_json(run_directory / "environment.json", tracker.record)
    if args.evaluate_test:
        # Test input is read only after the training/selection tracker completes.
        evaluation = RunTracker(root / "logs/environment", {
            "part": args.task, "task": "binary" if args.task == "A" else "five-class",
            "model": model_name, "seed": args.seed, "run_type": "final", "stage": "evaluation",
            "purpose": "final test evaluation of validation-selected model",
            "device": options["device"], "batch_size": options["batch_size"],
            "cache_used": image_required, "checkpoint_used": model is not None,
            "training_experiment_id": tracker.record["experiment_id"],
        }, config=energy_config(root))
        with evaluation, ExitStack() as datasets:
            validate_manifest_sources(root, args.task, splits=("test",))
            test_rows = read_jsonl(processed / "test.jsonl")
            evaluation.update(examples_processed=len(test_rows), dataset_fraction=1.0)
            if model is None:
                test_metrics, test_probabilities, test_indices = _majority_evaluate(test_rows, majority_probabilities, labels)
            else:
                checkpoint = torch.load(run_directory / "selected_checkpoint.pt", map_location=device, weights_only=True)
                model.load_state_dict(checkpoint["state_dict"])
                test_data = datasets.enter_context(CrisisDataset(test_rows, **dataset_options))
                test_loader = DataLoader(test_data, shuffle=False, **loader_options)
                test_metrics, test_probabilities, test_indices = _evaluate(model, test_loader, device, labels)
            _write_predictions(run_directory / "test_predictions.jsonl", test_rows, test_probabilities, test_indices, labels)
            write_json(run_directory / "test_metrics.json", test_metrics)
            evaluation.update(validation_macro_f1=best_metrics["macro_f1"], test_macro_f1=test_metrics["macro_f1"])
        write_json(run_directory / "test_environment.json", evaluation.record)
        result.update({"test_evaluated": True, "test_macro_f1": test_metrics["macro_f1"],
                       "test_runtime_seconds": evaluation.record["runtime_seconds"],
                       "test_experiment_id": evaluation.record["experiment_id"]})
    write_json(run_directory / "summary.json", result)
    return result


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = run_experiment(args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
