"""Summarize preparation and pilot evidence; never presents pilots as final scores."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .common import energy_config, read_json, write_json
from .tracking import RunTracker


def environmental_summary(root):
    records = [read_json(path) for path in sorted((root / "logs/environment/records").glob("*.json"))]
    complete = [row for row in records if row.get("runtime_seconds") is not None]
    config = energy_config(root)
    factor = config["carbon_intensity_g_per_kwh"] / 1000.0
    stages = defaultdict(lambda: {"runs": 0, "runtime_seconds": 0.0, "energy_kwh": 0.0})
    for row in complete:
        category = "Part_C" if row.get("part") == "C" else row.get("stage", "unclassified")
        group = stages[category]
        group["runs"] += 1
        group["runtime_seconds"] += row["runtime_seconds"]
        group["energy_kwh"] += row.get("energy_kwh") or 0.0
    for group in stages.values():
        group["emissions_kgco2e_recalculated"] = group["energy_kwh"] * factor
    energy = sum(row.get("energy_kwh") or 0.0 for row in complete)
    with (root / "reports/emissions_recalculated.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment_id", "original_carbon_intensity_g_per_kwh",
                                                   "energy_kwh", "original_emissions_kgco2e", "uk_factor_g_per_kwh",
                                                   "emissions_kgco2e_recalculated"])
        writer.writeheader()
        for row in complete:
            writer.writerow({"experiment_id": row["experiment_id"],
                             "original_carbon_intensity_g_per_kwh": row.get("carbon_intensity_g_per_kwh"),
                             "energy_kwh": row.get("energy_kwh"), "original_emissions_kgco2e": row.get("emissions_kgco2e"),
                             "uk_factor_g_per_kwh": factor * 1000,
                             "emissions_kgco2e_recalculated": None if row.get("energy_kwh") is None else row["energy_kwh"] * factor})
    return {"completed_or_failed_runs": len(complete), "run_types": dict(Counter(row["run_type"] for row in complete)),
            "pending_records": [row["experiment_id"] for row in records if row.get("runtime_seconds") is None],
            "missing_energy_records": [row["experiment_id"] for row in complete if row.get("energy_kwh") is None],
            "energy_kwh": energy, "energy_kwh_low": sum(row.get("energy_kwh_low") or 0.0 for row in complete),
            "energy_kwh_high": sum(row.get("energy_kwh_high") or 0.0 for row in complete),
            "emissions_kgco2e_recalculated": energy * factor,
            "factor_gco2e_per_kwh": factor * 1000, "factor_source": config["carbon_intensity_source"],
            "emissions_method": "Derived from each original energy estimate with current common UK factor. Original per-run carbon assumptions and emissions are preserved, including early illustrative scenarios.",
            "measurement_method": "Engineering estimate from elapsed time and assumed power; not directly measured electricity",
            "by_stage": dict(stages)}


def make_figures(root, audit, pilot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = root / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#287D8E", "#D59649"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    names = {"not_informative": "Not informative", "informative": "Informative", "affected_individuals": "Affected individuals",
             "infrastructure_and_utility_damage": "Infrastructure damage", "rescue_volunteering_or_donation_effort": "Rescue / donation",
             "other_relevant_information": "Other relevant information", "not_humanitarian": "Not humanitarian"}
    for axis, task, color in zip(axes, ("A", "B"), colors):
        counts = audit["tasks"][task]["train"]["labels"]
        labels = [names[label] for label in counts]
        bars = axis.barh(labels, list(counts.values()), color=color, height=0.6)
        axis.bar_label(bars, padding=5, fmt="%.0f")
        axis.set_xlim(0, max(counts.values()) * 1.18)
        axis.set_xlabel("Training examples")
        axis.set_title(f"Part {task} | Retained training labels", loc="left", fontweight="bold")
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.15)
        axis.set_axisbelow(True)
    figure.savefig(output / "training_class_distribution.png", dpi=160)
    plt.close(figure)

    if pilot:
        results = [row for row in pilot["configurations"] if row["model"] != "majority"]
        labels = [row["task"] + " | " + row["model"].replace("_", " ") for row in results]
        figure, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
        bars = axis.barh(labels, [row["runtime_seconds"] for row in results],
                         color=[colors[0] if row["task"] == "A" else colors[1] for row in results], height=.65)
        axis.bar_label(bars, fmt="%.2f s", padding=5)
        axis.invert_yaxis()
        axis.set_xlim(0, max(row["runtime_seconds"] for row in results) * 1.2)
        axis.set_xlabel("Elapsed seconds (setup + training + validation + saved outputs)")
        axis.set_title("CPU pilot runtime | 512 train / 256 validation / 2 epochs", loc="left", fontweight="bold")
        axis.text(0, 1.01, "Seed 0 only. Pilot timing, not final model comparisons. Test set unused.",
                  transform=axis.transAxes, fontsize=9, color="#555555")
        axis.grid(axis="x", alpha=.15)
        axis.set_axisbelow(True)
        figure.savefig(output / "pilot_runtime.png", dpi=160)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    audit = read_json(root / "reports/data_audit.json")
    pilot_path = root / "reports/pilot_summary.json"
    pilot = read_json(pilot_path) if pilot_path.exists() else None
    with RunTracker(root / "logs/environment", {"part": "A/B", "task": "preparation_report", "model": "matplotlib",
                    "stage": "artefacts", "run_type": "debug", "device": "cpu", "purpose": "Generate preparation and runtime figures"}, energy_config(root)):
        make_figures(root, audit, pilot)
    summary = environmental_summary(root)
    write_json(root / "reports/environment_summary.json", summary)
    records = [read_json(path) for path in (root / "logs/environment/records").glob("*.json")]
    status = {"data": audit, "features": read_json(root / "data/cache/resnet18/metadata.json"),
              "verification": read_json(root / "reports/verification.json"), "pilot": pilot,
              "environment": summary,
              "formal_training_started": any(row.get("stage") == "final_training" for row in records),
              "test_scores_computed": any((root / "results/runs").glob("*/test_metrics.json"))}
    write_json(root / "reports/preparation_status.json", status)
    print(f"Reports updated; {summary['completed_or_failed_runs']} tracked runs, estimated {summary['energy_kwh']:.6f} kWh", flush=True)


if __name__ == "__main__":
    main()
