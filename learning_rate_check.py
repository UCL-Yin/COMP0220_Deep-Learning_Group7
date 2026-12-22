"""learning_rate_check.py - does the selected Part B fusion learning rate explain the plain cross-entropy result?

The grid search selected lr = 0.003 for Part B fusion. With plain cross-entropy this model almost
never predicts affected_individuals. Muxin's independent pipeline uses lr = 0.001 throughout and
reports a higher plain cross-entropy score. This script retrains both Part B fusion models
(cross-entropy and class-weighted) with lr = 0.001 and nothing else changed (seeds 0, 1, 2).

This is a check only. The models reported in Section 7 stay the ones selected on validation.

The script reuses the notebook's own code (data, model, training loop and energy logger), so every
run here is also logged in results/experiment_log.csv.

Run it from the coursework folder after the notebook has been executed:
    python learning_rate_check.py
"""
import json

import pandas as pd

from notebook_code import load_notebook_code


nb = load_notebook_code()
selected = json.load(open("results/B_selected_configs.json"))

rows = []
for name in ["fusion_cnn", "fusion_cnn_weighted"]:
    for lr in [selected[name]["lr"], 0.001]:
        config = dict(selected[name], lr=lr)       # the selected settings with only lr changed
        for seed in nb["FINAL_SEEDS"]:
            purpose = "additional analysis: Part B learning-rate check"
            result = nb["run_experiment"](config, seed, "final", purpose=purpose)
            result = nb["evaluate_final"](result, purpose=purpose + ", evaluate")
            rows.append({"model": name, "lr": lr, "seed": seed,
                         "val_macro_f1": result["val"]["macro_f1"],
                         "test_macro_f1": result["test"]["macro_f1"],
                         "test_accuracy": result["test"]["accuracy"],
                         "affected_individuals_correct":
                             result["test"]["per_class"]["affected_individuals"]["correct"],
                         "best_epoch": result["best_epoch"],
                         "experiment_id": result["experiment_id"]})

per_seed = pd.DataFrame(rows)
# CSV: model, lr, seed, val_macro_f1, test_macro_f1, test_accuracy, affected_individuals_correct, best_epoch, experiment_id
per_seed.to_csv("results/learning_rate_check_per_seed.csv", index=False)

columns = ["val_macro_f1", "test_macro_f1", "test_accuracy", "affected_individuals_correct", "best_epoch"]
summary = per_seed.groupby(["model", "lr"])[columns].agg(["mean", "std"])
# CSV: model, lr, then mean and std of each column in `columns`
summary.to_csv("results/learning_rate_check_summary.csv")
print(summary.round(4).to_string())
