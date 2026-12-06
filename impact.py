"""Produce coursework environmental tables and a Matplotlib figure from the run ledger."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from energy import LEVELS, RUN_DIR, STAGES, Run


ROOT = Path(__file__).resolve().parent
STAGE_LABEL = dict(zip(STAGES, ["Development", "Final training", "Evaluation",
                                "Part C extension", "Artefact production"]))


def read_runs(directory):
    rows = []
    for path in sorted(directory.glob("*.json")):
        raw = path.read_bytes()
        row = json.loads(raw)
        if row["experiment_id"] != path.stem:
            raise ValueError(f"Mismatched run identifier {path.name}")
        row["source_sha256"] = hashlib.sha256(raw).hexdigest()
        if row["status"] in {"running", "registered"}:
            raise ValueError(f"Unfinished run {path.name}; inspect and reconcile it before aggregating.")
        rows.append(row)
    if not rows:
        raise ValueError(f"No completed run records in {directory}")
    return rows


EXTRACTION = "shared-resnet18-all-v1"


def load_study(results):
    old = read_runs(results/"historical_runs")
    new = read_runs(results/"runs")
    if sum(r["experiment_id"]==EXTRACTION for r in old) != 1 or len(old) != 89:
        raise ValueError("Expected the original 89-row archive with its shared frozen extraction")
    for source, group in (("provisional",old),("agreed",new)):
        for r in group:
            r["source"] = source
            r["registered_type"] = r["run_type"]
            r["registered_stage"] = r["stage"]
            r["registered_purpose"] = r["purpose"]
            if source == "provisional" and r["experiment_id"] != EXTRACTION:
                if r["run_type"] != "failed":
                    r["run_type"] = "exploratory"
                r["stage"] = "artefacts" if r["stage"]=="artefacts" else "development"
                r["reported"] = False
                r["purpose"] = "Superseded preliminary workflow. " + r["purpose"]
            if source == "provisional":
                r["val_f1"], r["test_f1"] = None, None
            if r["model"] == "video" or r["model"] == "synthetic-architecture-check" or (
                r["experiment_id"] in {"agreed-raw-feature-check-v1","agreed-raw-feature-comparison-v2"}
            ):
                r["scaling"] = "fixed"
            r["scaling_rule"] = ("fixed budget for artefact, startup or targeted checks" if split_fixed(r)==1 else
                                 ("timed setup fixed; remaining workload per example" if r.get("fixed_seconds") else
                                  "data-dependent or mixed workload without a separate fixed timer"))
            r["fixed_allocated_s"] = r["runtime_seconds"]*split_fixed(r)
            r["variable_allocated_s"] = r["runtime_seconds"]-r["fixed_allocated_s"]
    if len({r["experiment_id"] for r in old+new}) != len(old+new):
        raise ValueError("A physical execution appears in both ledgers")
    adjust_overlap(old+new)
    return old+new


def adjust_overlap(rows):
    """Share RAM and cap component utilisation during observed same-workstation overlap."""
    intervals = []
    for i, r in enumerate(rows):
        r["overlap_seconds"] = 0.
        for level in LEVELS:
            r["raw_energy_"+level+"_kwh"] = r["energy_"+level+"_kwh"]
        if r.get("started_utc"):
            start = datetime.fromisoformat(r["started_utc"]).timestamp()
            intervals.append((i,start,start+r["runtime_seconds"]))
    points = sorted({v for _,a,b in intervals for v in (a,b)})
    for a,b in zip(points,points[1:]):
        active = [rows[i] for i,s,e in intervals if s<=a and b<=e]
        if len(active) < 2:
            continue
        for r in active:
            r["overlap_seconds"] += b-a
        for level in LEVELS:
            inputs = [r["power_scenarios"][level] for r in active]
            cpu_scale = max(1., sum(i["cpu_fraction"] for i in inputs))
            gpu_scale = max(1., sum(i["gpu_fraction"] for i in inputs))
            ram_total = sum(i["ram_w"] for i in inputs)
            ram_share = max(i["ram_w"] for i in inputs)/ram_total if ram_total else 0
            for r, p in zip(active,inputs):
                corrected = (p["cpu_reference_w"]*p["cpu_fraction"]/cpu_scale +
                             p["gpu_reference_w"]*p["gpu_fraction"]/gpu_scale +
                             p["ram_w"]*ram_share)*p["pue"]
                delta = (corrected-p["effective_w"])*(b-a)/3_600_000
                r[f"energy_{level}_kwh"] += delta
                r[f"emissions_{level}_kg"] += delta*p["intensity_g_per_kwh"]/1000


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def totals(rows):
    result = {"runs": len(rows), "runtime_s": sum(row["runtime_seconds"] for row in rows),
              "epochs": sum(row["epochs"] or 0 for row in rows)}
    for level in LEVELS:
        result[f"energy_{level}_kwh"] = sum(row[f"energy_{level}_kwh"] for row in rows)
        result[f"emissions_{level}_kg"] = sum(row[f"emissions_{level}_kg"] for row in rows)
    return result


def is_train(row):
    return row["activity"] in {"training", "train"}


def stage_table(rows):
    total = totals(rows)
    result = []
    for stage in STAGES:
        subset = [r for r in rows if r["stage"] == stage]
        data = totals(subset)
        result.append({"stage": stage, **data, "share_pct": 100 * data["energy_central_kwh"] /
                       total["energy_central_kwh"] if total["energy_central_kwh"] else 0})
    return result


def split_fixed(row):
    if row.get("scaling") == "fixed" or (
        row["stage"] == "artefacts" and row.get("scaling") != "linear"
    ):
        return 1.0
    runtime = row["runtime_seconds"]
    if not runtime:
        return 0.0
    return min(1.0, max(0.0, row.get("fixed_seconds", 0) / runtime))


def scales(rows):
    results = []
    for scale in (1, 10, 100):
        entry = {"dataset_multiplier": scale, "runs": len(rows)}
        for metric, unit in (("energy", "kwh"), ("emissions", "kg")):
            for level in LEVELS:
                field = f"{metric}_{level}_{unit}"
                fixed = sum(row[field] * split_fixed(row) for row in rows)
                variable = sum(row[field] * (1 - split_fixed(row)) for row in rows)
                if level == "central":
                    entry[f"fixed_{metric}_{unit}"] = fixed
                    entry[f"variable_{metric}_{unit}"] = scale * variable
                entry[field] = fixed + scale * variable
        results.append(entry)
    return results


def families(rows, config):
    """Match test metrics to the agreed experiments; preserve all cost in the phase table."""
    table = []
    for part, names in config["part_models"].items():
        for model in names:
            expected = [0] if model == "majority" else config["seeds"]
            selected = [r for r in rows if r["source"] == "agreed" and r["part"] == part and
                        r["model"] == model and r["stage"] in {"final_training", "evaluation", "part_c"}]
            scores = {}
            for r in selected:
                if r["status"] in {"completed", "early-stopped"} and r.get("test_f1") is not None:
                    if r["seed"] in scores and not math.isclose(scores[r["seed"]], r["test_f1"]):
                        raise ValueError(f"Conflicting locked scores for {part}/{model}/{r['seed']}")
                    scores[r["seed"]] = r["test_f1"]
            if set(scores) != set(expected):
                raise ValueError(f"Incomplete agreed test scores for {part}/{model}: {sorted(scores)}")
            fits = {r["seed"]: r for r in selected if is_train(r) and r.get("val_f1") is not None and
                    r["status"] in {"completed","early-stopped"}}
            if set(fits) != set(expected):
                raise ValueError(f"Incomplete fits for {part}/{model}")
            cost = totals(selected)
            f1 = mean(scores.values())
            table.append({"part": part, "model": model, "seeds": len(expected), "seed_values": expected,
                          "mean_validation": mean(r["val_f1"] for r in fits.values()), "mean_test_f1": f1,
                          **cost, "f1_per_kwh": f1 / cost["energy_central_kwh"],
                          "f1_per_kg": f1 / cost["emissions_central_kg"]})
    return table


def paired_costs(table):
    look = {(r["part"], r["model"]): r for r in table}
    out = []
    for part, base, candidate in [("A","image","concat_cnn"), ("A","concat_cnn","concat_lstm"),
                                  ("B","concat_ce","concat_weighted"), ("C","gate","gate_dropout")]:
        a, b = look[part, base], look[part, candidate]
        gain = b["mean_test_f1"] - a["mean_test_f1"]
        carbon = b["emissions_central_kg"] - a["emissions_central_kg"]
        out.append({"part":part, "baseline":base, "candidate":candidate, "delta_f1":gain,
                    "delta_carbon_kg":carbon, "kg_per_point01":carbon/(100*gain) if gain>0 else None,
                    "candidate_dominated":gain<=0 and carbon>0, "baseline_dominated":gain>=0 and carbon<0})
    return out


def check_scores(results, table):
    for item in table:
        scores = []
        for seed in item["seed_values"]:
            path = results/"metrics"/f"{item['part']}__{item['model']}__{seed}.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            scores.append(metrics["scores"]["test"]["complete"]["macro_f1"])
        if not math.isclose(mean(scores),item["mean_test_f1"],abs_tol=1e-10):
            raise ValueError(f"Score mismatch with locked checkpoints for {item['part']}/{item['model']}")
    with (results/"analysis/paired_intervals.csv").open(encoding="utf-8",newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["part"]=="C" and r["condition"]=="incomplete_mean"
                and r["model"]=="gate_dropout" and r["comparator"]=="gate"]
    if len(rows)!=1:
        raise ValueError("Missing unique incomplete-input comparison for gated dropout")
    return {k:float(rows[0][k]) for k in ("delta_macro_f1","lower","upper")}


def draw(rows, *outputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = stage_table(rows)
    scenarios = scales(rows)
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "axes.titleweight": "bold"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 2.5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    grouped.sort(key=lambda r: r["energy_central_kwh"], reverse=True)
    positions = list(range(len(grouped)))
    values = [1000 * r["energy_central_kwh"] for r in grouped]
    ax.barh(positions, values, color=["#167470"] + ["#7197a1"] * (len(values) - 1), height=.61)
    ax.set_yticks(positions, [STAGE_LABEL[r["stage"]] for r in grouped])
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(values) * 1.30, 1e-9))
    for i, (value, r) in enumerate(zip(values, grouped)):
        ax.text(value + max(values) * .025, i, f"{r['share_pct']:.1f}%", va="center", fontsize=8)
    ax.set_title("Electricity by workflow stage", loc="left")
    ax.set_xlabel("Central estimate (Wh)")
    ax.grid(axis="x", alpha=.16)
    x = [1, 10, 100]
    y = [s["energy_central_kwh"] for s in scenarios]
    bx.fill_between(x, [s["energy_low_kwh"] for s in scenarios],
                    [s["energy_high_kwh"] for s in scenarios],
                    color="#a4d7c7", alpha=.62, label="Power sensitivity")
    bx.plot(x, y, color="#165d66", lw=2.2, marker="o", markersize=5, label="Central estimate")
    bx.set(xscale="log", yscale="log", xlabel="Dataset size relative to experiment", ylabel="Electricity (kWh)")
    bx.set_xticks(x, ["1×", "10×", "100×"])
    bx.set_title("Scaling with fixed search budget", loc="left")
    bx.grid(axis="y", which="major", alpha=.20)
    bx.legend(frameon=False, fontsize=8, loc="upper left")
    for out in outputs:
        if out.suffix.lower() == ".pdf":
            # The ACM report places the complete stage table beside this scaling panel.
            fig.canvas.draw()
            area = bx.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(out, dpi=200, facecolor="white", bbox_inches=area.padded(.05))
        else:
            fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def summarize(rows, config):
    training = [r for r in rows if is_train(r)]
    failed = [r for r in rows if r["run_type"] == "failed"]
    unreported = [r for r in rows if r["run_type"] == "exploratory" and not r["reported"]]
    wasted = failed + unreported
    spent = totals(training)["energy_central_kwh"]
    loss = totals(wasted)["energy_central_kwh"]
    direct = families(rows, config)
    group_keys = sorted({(r["source"],r["model"]) for r in rows})
    by_family = [{"source":s,"family":m,**totals([r for r in rows if r["source"]==s and r["model"]==m])}
                 for s,m in group_keys]
    return {"total":totals(rows), "run_types":dict(Counter(r["run_type"] for r in rows)),
            "statuses":dict(Counter(r["status"] for r in rows)), "by_stage":stage_table(rows),
            "by_model":direct, "by_family":by_family, "comparisons":paired_costs(direct), "scaling":scales(rows),
            "prospective_scaling":scales([r for r in rows if r["source"]=="agreed" or r["experiment_id"]==EXTRACTION]),
            "by_source":[{"source":s,**totals([r for r in rows if r["source"]==s])} for s in ("provisional","agreed")],
            "wasted_numerator_kwh":loss,"wasted_fraction":loss/spent,"all_training_kwh":spent,
            "failed_kwh":totals(failed)["energy_central_kwh"],
            "unreported_exploratory_kwh":totals(unreported)["energy_central_kwh"],
            "unreported_exploratory_training_kwh":totals([r for r in unreported if is_train(r)])["energy_central_kwh"],
            "within_training_wasted_fraction":totals([r for r in wasted if is_train(r)])["energy_central_kwh"]/spent,
            "fixed_seconds":sum(r["fixed_allocated_s"] for r in rows), "variable_seconds":sum(r["variable_allocated_s"] for r in rows),
            "clocked_overlap_job_seconds":sum(r["overlap_seconds"] for r in rows),
            "overlap_discount_kwh":sum(r["raw_energy_central_kwh"]-r["energy_central_kwh"] for r in rows)}


def main():
    from environment_report import narrative, write_latex
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--report", type=Path, default=ROOT/"report")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-id", help="Record a new figure rendering and freeze the evidence")
    mode.add_argument("--rebuild", action="store_true", help="Reproduce the frozen evidence and report offline")
    args = p.parse_args()
    out = args.results/"environment"
    out.mkdir(parents=True, exist_ok=True)
    figs = args.report/"figures"
    figs.mkdir(parents=True, exist_ok=True)
    rows = load_study(args.results)
    config = json.loads((args.results/"configs/experiment.json").read_text(encoding="utf-8"))
    incomplete = check_scores(args.results,families(rows,config))
    outputs = [out/"environment.png",figs/"environment.pdf"]
    if args.rebuild:
        snapshot = json.loads((out/"impact.json").read_text(encoding="utf-8"))
        job = snapshot["figure_run_id"]
        manifest = {r["experiment_id"]:r["source_sha256"] for r in rows}
        if manifest != snapshot["ledger_sha256"]:
            raise ValueError("Run records changed after the snapshot; register a new reporting run.")
        draw([r for r in rows if r["experiment_id"]!=job],*outputs)
    else:
        job = args.run_id
        with Run(job, part="shared",task="both",model="environmental-figure",seed=None,
                 stage="artefacts",purpose="Render final environmental comparison and scaling figure",
                 run_dir=args.results/"runs",cache="Original run JSON and agreed results",scaling="fixed"):
            draw(rows,*outputs)
        rows = load_study(args.results)
    result = summarize(rows,config)
    result["c_incomplete_outcome"] = incomplete
    result["figure_run_id"] = job
    result["ledger_sha256"] = {r["experiment_id"]:r["source_sha256"] for r in rows}
    result["section_markdown"] = narrative(rows,result)
    (out/"impact.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    write_csv(out/"experiment_log.csv",rows)
    for key in ("by_stage","by_model","by_family","by_source","scaling","prospective_scaling","comparisons"):
        write_csv(out/f"{key}.csv",result[key])
    (out/"section.md").write_text(result["section_markdown"],encoding="utf-8")
    write_latex(result,args.report/"energy.tex")
    print(f"{len(rows)} jobs, {result['total']['energy_central_kwh']:.6g} kWh, "
          f"{result['total']['emissions_central_kg']:.6g} kgCO2e, wasted {result['wasted_fraction']:.2%}")


if __name__ == "__main__":
    main()
