"""Exercise all eight compulsory learned configurations without using test data."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median

from .common import read_json, write_json
from .train import build_parser, run_experiment

CONFIGURATIONS = [
    ("A", "text", "cnn", "ce"),
    ("A", "image", "cnn", "ce"),
    ("A", "fusion", "cnn", "ce"),
    ("A", "fusion", "bilstm", "ce"),
    ("B", "text", "cnn", "ce"),
    ("B", "image", "cnn", "ce"),
    ("B", "fusion", "cnn", "ce"),
    ("B", "fusion", "cnn", "weighted"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--validation-limit", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    target = root / "reports/pilot_summary.json"
    if target.exists() and not args.rerun:
        print("Pilot summary already exists; use --rerun only when another recorded pilot is needed.")
        return
    results = []
    parser = build_parser()
    for task, architecture, encoder, loss in CONFIGURATIONS + [("A", "majority", "cnn", "ce")]:
        values = ["--root", str(root), "--task", task, "--architecture", architecture,
                  "--text-encoder", encoder, "--loss", loss, "--seed", "0", "--run-type", "debug",
                  "--train-limit", str(args.train_limit), "--validation-limit", str(args.validation_limit),
                  "--epochs", str(args.epochs), "--device", "cpu"]
        if args.rerun:
            values += ["--reason-for-rerun", "explicit pilot rerun after framework/configuration change"]
        result = run_experiment(parser.parse_args(values))
        config = read_json(Path(result["run_directory"]) / "configuration.json")
        train_epoch = median(result["epoch_training_seconds"]) if result["epoch_training_seconds"] else 0.0
        validation_epoch = median(result["epoch_validation_seconds"]) if result["epoch_validation_seconds"] else 0.0
        result.update({"pilot_train_examples": config["train_examples"],
                       "pilot_validation_examples": config["validation_examples"],
                       "median_train_epoch_seconds": train_epoch,
                       "estimated_full_train_epoch_seconds": train_epoch * config["full_train_examples"] / config["train_examples"],
                       "estimated_full_validation_epoch_seconds": validation_epoch * config["full_validation_examples"] / config["validation_examples"]})
        results.append(result)
        print(f"Pilot {task}/{result['model']}: {result['runtime_seconds']:.2f}s; selected epoch {result['selected_epoch']}", flush=True)
        write_json(root / "reports/pilot_progress.json", results)
    ceiling = sum(3 * 20 * (row["estimated_full_train_epoch_seconds"] + row["estimated_full_validation_epoch_seconds"]) for row in results if row["model"] != "majority")
    summary = {"purpose": "Framework correctness and CPU runtime pilot, not final coursework model comparison",
               "seed": 0, "test_evaluated": False, "device": "cpu", "configurations": results,
               "linear_estimate_24_runs_20_epochs_train_plus_validation_seconds": ceiling,
               "timing_warning": "Subset timing extrapolation only. Full vocabulary is used. Cache creation, model setup, artifact saving and final test are outside the extrapolated time. Early stopping may reduce epochs; thermal, batching and background loads change throughput."}
    write_json(target, summary)
    columns = ["task", "model", "seed", "pilot_train_examples", "pilot_validation_examples", "epochs_completed",
               "trainable_parameters", "runtime_seconds", "training_seconds", "validation_macro_f1",
               "estimated_full_train_epoch_seconds", "estimated_full_validation_epoch_seconds", "experiment_id"]
    with (root / "reports/pilot_timings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
