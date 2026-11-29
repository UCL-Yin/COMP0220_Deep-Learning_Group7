"""Aggregate final Part A runs and prepare auditable figures and error cases."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil

import numpy as np

from .common import energy_config, read_json, read_jsonl, write_json
from .tracking import RunTracker

ORDER = ["majority", "text_cnn", "image", "fusion_cnn", "fusion_bilstm"]
NAMES = {"majority": "Majority", "text_cnn": "TextCNN", "image": "Image MLP",
         "fusion_cnn": "Fusion + CNN", "fusion_bilstm": "Fusion + BiLSTM"}


def export_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(root, campaign):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
    expected = read_jsonl(root / "data/processed/A/test.jsonl")
    expected_ids = [(row["tweet_id"], row["image_id"]) for row in expected]
    image_audit = read_json(root / "data/processed/image_audit.json")
    train_hashes = {image_audit[row["image_id"]]["sha256"] for row in read_jsonl(root / "data/processed/A/train.jsonl")}
    unseen = np.array([image_audit[row["image_id"]]["sha256"] not in train_hashes for row in expected])
    rows, predictions, detailed = [], {}, {}
    for trained in campaign["runs"].values():
        directory = root / "results/runs" / trained["experiment_id"]
        summary = read_json(directory / "summary.json")
        metrics = read_json(directory / "test_metrics.json")
        predicted = read_jsonl(directory / "test_predictions.jsonl")
        if [(row["tweet_id"], row["image_id"]) for row in predicted] != expected_ids:
            raise ValueError("Models were not evaluated on identical ordered examples")
        truth = np.array([row["label"] == "informative" for row in expected], dtype=int)
        output = np.array([row["predicted_label"] == "informative" for row in predicted], dtype=int)
        if [row["true_label"] for row in predicted] != [row["label"] for row in expected]:
            raise ValueError("Prediction labels differ from official test manifest")
        values = {"test_macro_f1": f1_score(truth, output, labels=[0, 1], average="macro", zero_division=0),
                  "accuracy": accuracy_score(truth, output), "informative_precision": precision_score(truth, output, zero_division=0),
                  "informative_recall": recall_score(truth, output, zero_division=0)}
        stored = [metrics["macro_f1"], metrics["accuracy"], metrics["per_class"]["informative"]["precision"], metrics["per_class"]["informative"]["recall"]]
        if not np.allclose(list(values.values()), stored, atol=1e-12, rtol=0):
            raise ValueError("Independent sklearn metric verification failed")
        if confusion_matrix(truth, output, labels=[0, 1]).tolist() != metrics["confusion_matrix"]:
            raise ValueError("Independent confusion matrix verification failed")
        training = read_json(directory / "environment.json")
        evaluation = read_json(directory / "test_environment.json")
        total_energy = training["energy_kwh"] + evaluation["energy_kwh"]
        rows.append({"model": summary["model"], "seed": summary["seed"], "experiment_id": summary["experiment_id"],
                     "validation_macro_f1": summary["validation_macro_f1"], "selected_epoch": summary["selected_epoch"],
                     "epochs_completed": summary["epochs_completed"], **values,
                     "trainable_parameters": summary["trainable_parameters"], "training_seconds": summary["training_seconds"],
                     "test_examples_without_train_image_overlap": int(unseen.sum()),
                     "unseen_image_macro_f1": float(f1_score(truth[unseen], output[unseen], labels=[0, 1], average="macro", zero_division=0)),
                     "unseen_image_accuracy": float(accuracy_score(truth[unseen], output[unseen])),
                     "training_run_seconds": summary["runtime_seconds"], "evaluation_seconds": evaluation["runtime_seconds"],
                     "energy_kwh_training_and_test": total_energy,
                     "emissions_kgco2e_training_and_test": total_energy * energy_config(root)["carbon_intensity_g_per_kwh"] / 1000})
        predictions[summary["experiment_id"]] = predicted
        detailed[summary["experiment_id"]] = {"summary": summary, "metrics": metrics, "history": read_json(directory / "history.json")}
    return rows, predictions, detailed


def aggregate(rows):
    aggregated = []
    fields = ["validation_macro_f1", "test_macro_f1", "accuracy", "informative_precision", "informative_recall",
              "training_seconds", "training_run_seconds", "evaluation_seconds", "energy_kwh_training_and_test", "emissions_kgco2e_training_and_test",
              "unseen_image_macro_f1", "unseen_image_accuracy"]
    for model in ORDER:
        group = [row for row in rows if row["model"] == model]
        if len(group) != (1 if model == "majority" else 3):
            raise ValueError(f"Incomplete seed comparison: {model}")
        if len(set(row["trainable_parameters"] for row in group)) != 1:
            raise ValueError("Parameter budget changed between seeds")
        result = {"model": model, "seeds": len(group), "trainable_parameters": group[0]["trainable_parameters"]}
        for field in fields:
            result[field + "_mean"] = float(np.mean([row[field] for row in group]))
            result[field + "_std"] = float(np.std([row[field] for row in group], ddof=1)) if len(group) > 1 else 0.0
        result["total_energy_kwh_training_and_test"] = sum(row["energy_kwh_training_and_test"] for row in group)
        result["macro_f1_per_mean_run_kwh"] = result["test_macro_f1_mean"] / result["energy_kwh_training_and_test_mean"]
        aggregated.append(result)
    return aggregated


def select_cases(root, campaign, predictions):
    samples = read_jsonl(root / "data/processed/A/test.jsonl")
    audit = read_json(root / "data/processed/image_audit.json")
    train_hashes = {audit[row["image_id"]]["sha256"] for row in read_jsonl(root / "data/processed/A/train.jsonl")}
    chosen = campaign["representative_runs"]
    methods = ["fusion_cnn", "text_cnn", "image"]
    pools = {}
    counts = Counter()
    categories = {"100": "fusion_only_correct", "101": "fusion_and_image_correct", "110": "fusion_and_text_correct",
                  "011": "fusion_wrong_both_single_correct", "010": "fusion_wrong_text_correct", "001": "fusion_wrong_image_correct",
                  "111": "all_correct", "000": "all_wrong"}
    for position, sample in enumerate(samples):
        outputs = {method: predictions[chosen[method]][position] for method in methods}
        pattern = "".join("1" if outputs[method]["predicted_label"] == sample["label"] else "0" for method in methods)
        counts[categories[pattern]] += 1
        if audit[sample["image_id"]]["sha256"] in train_hashes:
            continue
        item = {**sample, "category": categories[pattern], "correctness_fusion_text_image": pattern,
                "train_exact_image_overlap": False,
                "predictions": {method: {"predicted_label": value["predicted_label"], "p_informative": value["probabilities"]["informative"],
                                          "experiment_id": chosen[method]} for method, value in outputs.items()}}
        pools.setdefault(pattern, []).append(item)
    selected, events, labels, ids = [], set(), set(), set()
    for pattern in ["100", "101", "110", "011", "010", "001"]:
        candidates = [row for row in pools.get(pattern, []) if row["image_id"] not in ids]
        if not candidates:
            continue
        candidate = min(candidates, key=lambda row: (row["event_name"] in events, row["label"] in labels, row["image_id"]))
        selected.append(candidate)
        ids.add(candidate["image_id"]); events.add(candidate["event_name"]); labels.add(candidate["label"])
    fallback = [row for key, group in pools.items() if key not in ("111", "000") for row in group if row["image_id"] not in ids]
    for candidate in sorted(fallback, key=lambda row: row["image_id"]):
        if len(selected) >= 6:
            break
        selected.append(candidate); ids.add(candidate["image_id"])
    annotation_path = root / "reports/part_a/case_annotations.json"
    annotations = read_json(annotation_path) if annotation_path.exists() else {}
    for position, case in enumerate(selected, 1):
        case["case_number"] = position
        if case["image_id"] in annotations:
            case["analysis_zh"] = annotations[case["image_id"]]
    return {"selection_rule": "One example per correctness pattern where available, prioritizing event and label diversity, then lexical image_id; no exact train-image duplicates. Descriptive cases, not a random performance sample.",
            "pattern_order": ["fusion_cnn", "text_cnn", "image"], "all_test_pattern_counts": dict(counts), "examples": selected}


def figures(root, aggregated, detailed, campaign, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    output = root / "reports/part_a/figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(10.4, 5), layout="constrained")
    positions = np.arange(len(ORDER))
    for offset, metric, label, color in [(-.18, "test_macro_f1", "Macro-F1", "#287D8E"), (.18, "accuracy", "Accuracy", "#D59649")]:
        bars = axis.bar(positions + offset, [row[metric + "_mean"] for row in aggregated], width=.34,
                        yerr=[row[metric + "_std"] for row in aggregated], capsize=3, label=label, color=color)
        axis.bar_label(bars, fmt="%.3f", padding=5, fontsize=9)
    axis.set_xticks(positions, [NAMES[model] for model in ORDER])
    axis.set_ylim(0, 1.05); axis.set_ylabel("Test score")
    axis.set_title("Part A | Mean and sample SD across seeds 0, 1, 2", loc="left", fontweight="bold")
    axis.legend(loc="upper left"); axis.grid(axis="y", alpha=.15); axis.set_axisbelow(True)
    figure.savefig(output / "model_comparison.png", dpi=180); plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(12.5, 8), layout="constrained")
    for axis, model in zip(axes.flat, ORDER):
        record = detailed[campaign["representative_runs"][model]]
        matrix = np.array(record["metrics"]["confusion_matrix"])
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axis.text(j, i, f"{matrix[i,j]}\n{normalized[i,j]:.1%}", ha="center", va="center", color="white" if normalized[i,j] > .55 else "black", fontsize=12)
        axis.set_xticks([0, 1], ["Not informative", "Informative"])
        axis.set_yticks([0, 1], ["Not informative", "Informative"])
        axis.set_xlabel("Predicted"); axis.set_ylabel("True")
        axis.set_title(f"{NAMES[model]} | seed {record['summary']['seed']}")
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, .8, "Each learned-model run was selected\nby median validation macro-F1\nbefore test evaluation.\n\nCounts and row percentages.\nTest N = 1,534.", va="top", linespacing=1.6)
    figure.savefig(output / "confusion_matrices.png", dpi=180); plt.close(figure)

    figure, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
    for column, model in enumerate(ORDER[1:]):
        for record in detailed.values():
            if record["summary"]["model"] != model:
                continue
            history = record["history"]
            epochs = [row["epoch"] for row in history]
            label = f"seed {record['summary']['seed']}"
            axes[0,column].plot(epochs, [row["validation_macro_f1"] for row in history], marker=".", label=label)
            axes[1,column].plot(epochs, [row["training_loss"] for row in history], marker=".", label=label)
        axes[0,column].set_title(NAMES[model]); axes[0,column].set_ylim(.35, 1)
        axes[0,column].set_ylabel("Validation macro-F1"); axes[1,column].set_ylabel("Training cross-entropy")
        axes[0,column].legend(fontsize=8)
        for row in (0, 1):
            axes[row,column].set_xlabel("Epoch"); axes[row,column].grid(alpha=.15)
    figure.savefig(output / "learning_curves.png", dpi=180); plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for axis, case in zip(axes.flat, cases["examples"]):
        with Image.open(root / "data/raw/images" / case["image_path"]) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(f"Case {case['case_number']} | {case['category'].replace('_', ' ')}\n{case['image_id']}", fontsize=9)
        axis.axis("off")
    figure.savefig(output / "six_cases.png", dpi=150); plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    root = parser.parse_args().root.resolve()
    campaign = read_json(root / "results/part_a/campaign.json")
    if campaign["status"] != "complete":
        raise ValueError("Finish all prespecified training and evaluations before analysis")
    output = root / "reports/part_a"
    output.mkdir(parents=True, exist_ok=True)
    with RunTracker(root / "logs/environment", {"part": "A", "task": "binary", "model": "results_analysis", "run_type": "exploratory",
                    "stage": "artefacts", "device": "cpu", "purpose": "Independent metrics verification, seed aggregation, plots and six-case selection"}, energy_config(root)):
        rows, predictions, detailed = collect(root, campaign)
        aggregated = aggregate(rows)
        export_csv(output / "per_run_results.csv", rows)
        export_csv(output / "model_summary.csv", aggregated)
        write_json(output / "model_summary.json", aggregated)
        cases = select_cases(root, campaign, predictions)
        write_json(output / "six_cases.json", cases)
        figures(root, aggregated, detailed, campaign, cases)
        model = campaign["selected_model"]
        selected_id = campaign["representative_runs"][model]
        shutil.copy2(root / "results/runs" / selected_id / "selected_checkpoint.pt", root / "results/part_a/selected_checkpoint.pt")
        write_json(root / "results/part_a/selected_model.json", {"model": model, "experiment_id": selected_id,
                   "rule": "Highest mean validation macro-F1 model, median-validation seed; frozen before test evaluation",
                   "selection_frozen_at_utc": campaign["representatives_frozen_at_utc"]})
    print("Part A metrics independently verified; tables, plots, six cases and selected checkpoint saved.", flush=True)


if __name__ == "__main__":
    main()
