"""Rebuild the two-page ACM environmental section from the final impact summary."""

import argparse
import json
from collections import Counter
from pathlib import Path


MODEL_NAMES = {"majority":"Prior", "text_cnn":"Text CNN", "image":"Image", "concat_cnn":"CNN fusion",
               "concat_lstm":"LSTM fusion", "concat_ce":"Fusion CE", "concat_weighted":"Weighted CE",
               "simple":"Simple fusion", "gate":"Gate", "gate_dropout":"Gate + drop"}
STAGE_NAMES = {"development":"Development","final_training":"Final training","evaluation":"Evaluation",
               "part_c":"Part C extension","artefacts":"Artefact production"}


def sig(value):
    return f"{value:.3g}"


def narrative(rows, result):
    t = result["total"]
    types = Counter(result["run_types"])
    old, current = result["by_source"]
    training = [r for r in rows if r["activity"] in {"training","train"}]
    historical_models = [r for r in training if r["source"]=="provisional" and r["run_type"]=="exploratory"]
    final_fits = [r for r in training if r["source"]=="agreed" and r["stage"] in {"final_training","part_c"}
                  and r["status"] in {"completed","early-stopped"}]
    first = rows[0]["hardware"]
    main = max(result["by_stage"],key=lambda r:r["energy_central_kwh"])
    largest = max(result["by_family"],key=lambda r:r["energy_central_kwh"])
    s = result["scaling"]
    pairs = result["comparisons"]
    cost = next(c for c in pairs if c["part"]=="A" and c["baseline"]=="image")
    a = next(r for r in result["by_model"] if r["part"]=="A" and r["model"]=="concat_cnn")
    marginal = (f"Its marginal cost was {sig(1000*cost['kg_per_point01'])} gCO₂e per 0.01 increase in F1."
                if cost["kg_per_point01"] is not None else "Its additional cost bought no complete-input F1 gain.")
    dominated = next((r for r in pairs if r["candidate_dominated"] or r["baseline_dominated"]),None)
    dominance = ""
    if dominated:
        worse, better = dominated["candidate"],dominated["baseline"]
        if dominated["baseline_dominated"]:
            worse,better=better,worse
        dominance = (f" In {dominated['part']}, {MODEL_NAMES[better]} exceeded {MODEL_NAMES[worse]} in "
                     "complete-input F1 with lower estimated emissions.")
    c_change = next(c for c in pairs if c["part"]=="C")
    incomplete = result["c_incomplete_outcome"]
    video = sum(r["fixed_allocated_s"] for r in rows if r["model"]=="video")
    early = sum(r["status"]=="early-stopped" for r in final_fits)
    return f"""## Environmental Impact of Model Development

### Boundary and method

The ledger covers local feature preparation, provisional work, agreed-split training, evaluation, replay and artefact production. Downloading the original data, routine writing, typesetting, delivery copying, monitors and hardware manufacture are excluded. We timed jobs on the {first['cpu_model'].replace(' 16-Core Processor','')} and {first['gpu_model']} workstation ({first['host_ram_gib']} GiB RAM). Without a wall meter, we estimated energy from hours multiplied by active watts and facility overhead. The central CPU-only estimate uses 28% of 170 W plus 8 W for RAM. GPU jobs use 18% of CPU reference power and 30% of 360 W, plus RAM. We used 1.10 for facility overhead and an illustrative UK intensity of 200 gCO₂e/kWh. Neither the physical site nor the hourly grid mix was verified.

### Computational activity

The {t['runs']} jobs include {types['debug']} debug, {types['exploratory']} exploratory, {types['final']} final and {types['failed']} failed. They accumulated {sig(t['runtime_s']/60)} job-minutes and {t['epochs']} training epochs. We retained {old['runs']} historical records, including {len(historical_models)} superseded fits and one shared image extraction. The agreed workflow added {current['runs']} jobs. Six earlier durations were recovered from shell timings. Known simultaneous jobs share RAM and respect processor power limits. Two earlier CPU previews without precise start times received an incremental CPU charge.

### Energy and emissions results

Central electricity was {sig(t['energy_central_kwh'])} kWh, or {sig(t['emissions_central_kg'])} kgCO₂e. Joint sensitivity scenarios give {sig(t['energy_low_kwh'])}–{sig(t['energy_high_kwh'])} kWh and {sig(t['emissions_low_kg'])}–{sig(t['emissions_high_kg'])} kgCO₂e. They vary utilisation, RAM (4–16 W), overhead (1–1.25) and electricity intensity (100–400 gCO₂e/kWh). {STAGE_NAMES[main['stage']]} accounted for {main['share_pct']:.1f}% of group electricity. The largest family allocation was {largest['family'].replace('-',' ')} in the {largest['source']} workflow ({sig(largest['energy_central_kwh'])} kWh). Failures plus unreported exploration consumed {sig(result['wasted_numerator_kwh'])} kWh, or {result['wasted_fraction']:.1%} of the {sig(result['all_training_kwh'])} kWh spent on training. This indicator includes discarded preliminary analyses.

### Relationship with model performance

Only agreed-split test predictions enter the comparison. In A, CNN fusion changed macro-F1 by {cost['delta_f1']:+.3f} against the image baseline. {marginal} Its direct efficiency was {a['f1_per_kwh']:,.0f} F1/kWh or {a['f1_per_kg']:,.0f} F1/kgCO₂e.{dominance} In C, whole-modality dropout changed complete-input F1 by {c_change['delta_f1']:+.3f} against the ordinary gate. Across incomplete conditions the mean gain was {incomplete['delta_macro_f1']:+.3f}, with a paired 95% interval from {incomplete['lower']:+.3f} to {incomplete['upper']:+.3f}. Three learned seeds support reliability; the deterministic prior needs one run.

### Scaling analysis

We held {sig(result['fixed_seconds'])} s fixed, including timed setup, failed startup and all {sig(video)} s of video production. The remaining {sig(result['variable_seconds'])} s cover data-dependent passes or mixed jobs without finer timers. Scaling both split populations by 10× or 100× retains their relative size, configuration count, epochs, hardware and seeds. Unseparated startup can inflate the projection, while cache or memory pressure can reduce throughput. Doubling the seeds and configurations would quadruple training search work at a given dataset size. Stored features grow with sample count and embedding width.

### Mitigation and reflection

The frozen cache covered 18,082 images once. Selecting agreed IDs avoided repeating the encoder for each model and seed. Saving scored predictions supported bootstrap intervals and review analysis without another fit. Validation stopping ended {early} of the {len(final_fits)} official fits early. The clearest avoidable expense was fitting preliminary models before confirming the required splits. A small label-contract check and a versioned split manifest would have caught the mismatch before training. An agreed-only repeat retaining the shared extractor would require about {sig(result['prospective_scaling'][1]['energy_central_kwh'])} kWh at 10× under the same assumptions.
"""


def tex(value):
    replacements = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$",
                    "₂": r"$_2$", "×": r"$\times$", "–": "--", "−": "$-$", "±": r"$\pm$"}
    return "".join(replacements.get(ch, ch) for ch in str(value))


def captioned_table(caption, label, spec, header, body):
    return "\n".join([r"\par\medskip\noindent\begin{minipage}{\linewidth}",
                      r"\centering\small\setlength{\tabcolsep}{3pt}", rf"\captionof{{table}}{{{caption}}}\label{{tab:{label}}}",
                      rf"\begin{{tabular}}{{{spec}}}\toprule", header,
                      r"\midrule", *body, r"\bottomrule\end{tabular}", r"\end{minipage}\par"])


def stage_table(result):
    output = []
    for r in result["by_stage"] + [{"stage":"total", **result["total"], "share_pct":100}]:
        style = r"\midrule " if r["stage"] == "total" else ""
        output.append(style + " & ".join([STAGE_NAMES.get(r["stage"], "Total"), str(r["runs"]),
                      f"{r['runtime_s']:.1f}", sig(r["energy_central_kwh"]*1000),
                      sig(r["emissions_central_kg"]*1000), f"{r['share_pct']:.1f}"]) + r" \\")
    return captioned_table("Operational footprint by stage, including figure production.",
                           "impact-stage", "@{}lrrrrr@{}",
                           r"Stage & Jobs & s & Wh & gCO$_2$e & \% \\", output)


def model_table(result):
    entries = result["by_model"]
    half = (len(entries)+1)//2
    def cells(r):
        return [r["part"]+" "+MODEL_NAMES[r["model"]], f"{r['mean_test_f1']:.3f}",
                sig(1000*r["energy_central_kwh"]), sig(1000*r["emissions_central_kg"]),
                f"{r['f1_per_kwh']:,.0f}"]
    lines = [" & ".join(cells(r) + (cells(entries[i+half]) if i+half<len(entries) else [""]*5)) + r" \\"
             for i,r in enumerate(entries[:half])]
    top = r"Model & F1 & Wh & g & F1/kWh"
    return captioned_table("Agreed-split complete-input macro-F1, direct electricity and gCO$_2$e. "
                           "Costs sum the fit and inference jobs for three seeds (one for Prior).",
                           "impact-model", r"@{}lrrrr@{\hspace{1.1em}}lrrrr@{}",
                           top+" & "+top+r" \\",lines)


def scaling_table(result):
    body = [" & ".join([str(r["dataset_multiplier"]) + r"$\times$", str(r["runs"]),
                        sig(r["fixed_energy_kwh"]), sig(r["variable_energy_kwh"]),
                        sig(r["energy_central_kwh"]), sig(r["emissions_central_kg"])]) + r" \\"
            for r in result["scaling"]]
    return captioned_table("Projected electricity and operational emissions under a fixed run schedule.",
                           "impact-scale", "@{}lrrrrr@{}",
                           r"Size & Jobs & Fixed kWh & Variable kWh & Total kWh & kgCO$_2$e \\", body)


def write_latex(result, path):
    pieces = result["section_markdown"].split("\n### ")
    if len(pieces) != 7:
        raise ValueError("The environmental report must contain six subsections")
    blocks = []
    for p in pieces[1:]:
        heading, body = p.split("\n", 1)
        blocks.append("\\subsubsection*{" + tex(heading.strip()) + "}\n" + tex(body.strip()))
    stage = stage_table(result)
    side_by_side = r"""\par\medskip\noindent\begin{minipage}[t]{.53\linewidth}
\vspace{0pt}\setlength{\tabcolsep}{3pt}
""" + stage + r"""
\end{minipage}\hfill\begin{minipage}[t]{.435\linewidth}
\vspace{0pt}\centering
\includegraphics[width=.9\linewidth]{figures/environment.pdf}
\captionof{figure}{Log--log electricity projection. Shading varies power and overhead. This figure precedes its own rendering charge.}
\label{fig:impact}\end{minipage}\par"""
    output = [r"\section{Environmental Impact of Model Development}\label{sec:impact}",
              *blocks[:3], side_by_side, r"\clearpage", blocks[3], model_table(result),
              blocks[4], scaling_table(result), blocks[5]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--impact", type=Path, default=root/"results/environment/impact.json")
    parser.add_argument("--out", type=Path, default=root/"report/energy.tex")
    args = parser.parse_args()
    write_latex(json.loads(args.impact.read_text(encoding="utf-8")), args.out)
