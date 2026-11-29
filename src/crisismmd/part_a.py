"""Complete the prespecified Part A campaign with validation-first test gating."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .common import read_json, sha256, write_json
from .evaluate import build_parser as evaluation_parser, evaluate_checkpoint
from .train import build_parser as training_parser, run_experiment

CONFIGURATIONS = [("text", "cnn"), ("image", "cnn"), ("fusion", "cnn"), ("fusion", "bilstm")]


def now():
    return datetime.now(timezone.utc).isoformat()


def representative_runs(runs):
    """Median validation macro-F1; seed breaks exact ties. No test scores used."""
    selected = {}
    for model in ("text_cnn", "image", "fusion_cnn", "fusion_bilstm"):
        candidates = [row for row in runs if row["model"] == model]
        if len(candidates) != 3 or sorted(row["seed"] for row in candidates) != [0, 1, 2]:
            raise ValueError(f"Need exactly seeds 0/1/2 for {model} before testing")
        selected[model] = sorted(candidates, key=lambda row: (row["validation_macro_f1"], row["seed"]))[1]["experiment_id"]
    return selected


def run_campaign(root: Path):
    root = root.resolve()
    directory = root / "results/part_a"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "campaign.json"
    core_files = ["configs/default.json", "src/crisismmd/models.py", "src/crisismmd/dataset.py", "src/crisismmd/train.py"]
    bindings = {name: sha256(root / name) for name in core_files}
    if path.exists():
        campaign = read_json(path)
        if campaign["bindings"] != bindings:
            raise ValueError("Campaign code/configuration changed; preserve and review this experiment before resuming")
    else:
        campaign = {"task": "A", "started_at_utc": now(), "bindings": bindings,
                    "protocol": {"seeds": [0, 1, 2], "max_epochs": 20, "selection": "validation macro-F1",
                                 "patience": 3, "settings": read_json(root / "configs/default.json"),
                                 "hyperparameter_search": "None; coursework defaults fixed before final training",
                                 "representative_rule": "median validation macro-F1 separately per model; seed breaks ties",
                                 "case_analysis_model": "fusion_cnn", "test_access": "only after all learned models are trained and representative runs are frozen"},
                    "runs": {}, "evaluations": {}, "status": "training"}
        write_json(path, campaign)
    parser = training_parser()
    for architecture, encoder in CONFIGURATIONS:
        for seed in (0, 1, 2):
            key = f"{architecture}_{encoder}_s{seed}"
            if key in campaign["runs"]:
                continue
            if campaign.get("test_access_started_at_utc"):
                raise ValueError("Cannot add training after this campaign has exposed test results")
            print(f"Starting Part A {architecture}/{encoder}, seed={seed}", flush=True)
            args = parser.parse_args(["--root", str(root), "--task", "A", "--architecture", architecture,
                                      "--text-encoder", encoder, "--seed", str(seed), "--epochs", "20",
                                      "--run-type", "final", "--device", "cpu"])
            result = run_experiment(args)
            campaign["runs"][key] = result
            write_json(path, campaign)
            print(f"Finished {key}: val macro-F1={result['validation_macro_f1']:.4f}, selected epoch={result['selected_epoch']}, {result['runtime_seconds']:.1f}s", flush=True)
    if "majority" not in campaign["runs"]:
        result = run_experiment(parser.parse_args(["--root", str(root), "--task", "A", "--architecture", "majority", "--seed", "0", "--run-type", "final"]))
        campaign["runs"]["majority"] = result
        write_json(path, campaign)
    if "representative_runs" not in campaign:
        campaign["representative_runs"] = representative_runs(list(campaign["runs"].values()))
        campaign["representative_runs"]["majority"] = campaign["runs"]["majority"]["experiment_id"]
        validation_means = {model: sum(row["validation_macro_f1"] for row in campaign["runs"].values() if row["model"] == model) / 3
                            for model in ("text_cnn", "image", "fusion_cnn", "fusion_bilstm")}
        campaign["selected_model"] = sorted(validation_means, key=lambda model: (-validation_means[model], model))[0]
        campaign["validation_means"] = validation_means
        campaign["representatives_frozen_at_utc"] = now()
        campaign["status"] = "evaluating"
        write_json(path, campaign)
        write_json(directory / "validation_selection.json", {"frozen_at_utc": campaign["representatives_frozen_at_utc"],
                                                            "rule": campaign["protocol"]["representative_rule"],
                                                            "runs": campaign["representative_runs"],
                                                            "selected_model": campaign["selected_model"],
                                                            "model_selection_rule": "highest mean validation macro-F1; median-validation seed checkpoint",
                                                            "validation_means": validation_means})
    if "test_access_started_at_utc" not in campaign:
        campaign["test_access_started_at_utc"] = now()
        write_json(path, campaign)
    for key, trained in campaign["runs"].items():
        if key in campaign["evaluations"]:
            continue
        run_directory = root / "results/runs" / trained["experiment_id"]
        summary = read_json(run_directory / "summary.json")
        if summary.get("test_evaluated"):
            result = {"experiment_id": summary["test_experiment_id"], "training_experiment_id": trained["experiment_id"],
                      "test_macro_f1": summary["test_macro_f1"], "reused_existing_evaluation": True}
        else:
            result = evaluate_checkpoint(evaluation_parser().parse_args(["--root", str(root), "--run-directory", str(run_directory)]))
        campaign["evaluations"][key] = result
        write_json(path, campaign)
        print(f"Evaluated {key}: test macro-F1={result['test_macro_f1']:.4f}", flush=True)
    campaign["status"] = "complete"
    campaign["completed_at_utc"] = now()
    write_json(path, campaign)
    return campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    run_campaign(parser.parse_args().root)


if __name__ == "__main__":
    main()
