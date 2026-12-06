"""Describe a fixed review budget on locked predictions, without fitting another classifier."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from energy import Run


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["condition"] == "complete"]


def review_estimate(rows, threshold):
    deferred = [r for r in rows if float(r["confidence"]) < threshold]
    total_errors = sum(r["pred"] != r["label"] for r in rows)
    deferred_errors = sum(r["pred"] != r["label"] for r in deferred)
    accepted = len(rows) - len(deferred)
    rare_deferred = sum(r["label"] == "affected_individuals" for r in deferred)
    return dict(threshold=threshold, n=len(rows), deferred=len(deferred), accepted=accepted,
                total_errors=total_errors, intercepted_errors=deferred_errors,
                review_share=len(deferred)/len(rows), error_capture=deferred_errors/max(1, total_errors),
                accepted_accuracy=1-(total_errors-deferred_errors)/max(1, accepted),
                rare_deferred=rare_deferred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    results = args.results
    chosen = json.loads((results/"selection.json").read_text())["parts"]
    with Run(args.run_id, part="A/B", task="paired", stage="evaluation", model="review-budget",
             seed=None, purpose="Apply first-quartile validation confidence rule to complete test inputs",
             run_dir=results/"runs", cache="Locked per-pair probabilities", activity="evaluation") as job:
        records = []
        for part in ("A", "B"):
            family = chosen[part]["selected_model"]
            for seed in (0, 1, 2):
                rows = read_table(results/"predictions"/f"{part}__{family}__{seed}.csv")
                dev = [r for r in rows if r["split"] == "dev"]
                test = [r for r in rows if r["split"] == "test"]
                threshold = float(np.quantile([float(r["confidence"]) for r in dev], .25))
                records.append(dict(part=part, model=family, seed=seed, **review_estimate(test, threshold)))
        out = results/"evaluation"
        out.mkdir(parents=True, exist_ok=True)
        with (out/"review_budget.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        job.update(examples_processed=sum(r["n"] for r in records))


if __name__ == "__main__":
    main()

