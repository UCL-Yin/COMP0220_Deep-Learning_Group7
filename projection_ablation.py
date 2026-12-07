"""Projection ablation: does the ReLU after the TextCNN projection cost Part B accuracy?

To give both text encoders 128 features, the TextCNN output (3 x 50 = 150 pooled filters in Part B)
is passed through a linear projection to 128 features followed by a ReLU. With the same settings,
text-only TextCNN in Part B dropped from 0.553 to 0.521 test macro-F1 after this change.

This script retrains the three Part B TextCNN models (text-only, fusion, fusion with class weights)
with one change: the ReLU after the projection is removed, so the projection is purely linear.
Everything else is the same: the selected settings, the training budget and seeds 0, 1, 2.

The script reuses the notebook's own code (data, model, training loop and energy logger), so every
run here is also logged in results/experiment_log.csv.

Run it from the coursework folder after the notebook has been executed:
    python projection_ablation.py
"""
import json

import pandas as pd
import torch
from torch import nn

from notebook_code import load_notebook_code


# ---------------------------------------------------------------------------
# 1. Load the notebook's code (data, model, training loop, energy logger)
# ---------------------------------------------------------------------------
nb = load_notebook_code()


# ---------------------------------------------------------------------------
# 2. TextCNN without the ReLU after the projection (otherwise identical to the notebook's)
# ---------------------------------------------------------------------------
NotebookTextCNN = nb["TextCNN"]


class TextCNNLinearProjection(NotebookTextCNN):
    def forward(self, tokens):
        x = self.embedding(tokens).unsqueeze(1)
        pooled = [torch.relu(conv(x)).squeeze(3).max(dim=2).values for conv in self.convs]
        return self.projection(torch.cat(pooled, dim=1))         # no ReLU here


# ---------------------------------------------------------------------------
# 3. Run the comparison
# ---------------------------------------------------------------------------
selected = json.load(open("results/B_selected_configs.json"))
MODELS = ["text_cnn", "fusion_cnn", "fusion_cnn_weighted"]
notebook_make_experiment_id = nb["make_experiment_id"]


def make_experiment_id_linear(config, seed, run_type):
    return notebook_make_experiment_id(config, seed, run_type) + "_linearproj"


rows = []
for variant in ["relu", "linear"]:
    if variant == "relu":
        # The notebook's final runs already use this setup: reuse their saved results
        nb["TextCNN"] = NotebookTextCNN
        nb["make_experiment_id"] = notebook_make_experiment_id
    else:
        nb["TextCNN"] = TextCNNLinearProjection            # build_model now uses this class
        nb["make_experiment_id"] = make_experiment_id_linear

    for name in MODELS:
        for seed in nb["FINAL_SEEDS"]:
            purpose = "additional analysis: projection ablation (no ReLU after TextCNN projection)"
            result = nb["run_experiment"](selected[name], seed, "final", purpose=purpose)
            result = nb["evaluate_final"](result, purpose=purpose + ", evaluate")
            rows.append({"model": name, "projection": variant, "seed": seed,
                         "val_macro_f1": result["val"]["macro_f1"],
                         "test_macro_f1": result["test"]["macro_f1"],
                         "test_accuracy": result["test"]["accuracy"],
                         "affected_individuals_correct":
                             result["test"]["per_class"]["affected_individuals"]["correct"],
                         "best_epoch": result["best_epoch"],
                         "experiment_id": result["experiment_id"]})

nb["TextCNN"] = NotebookTextCNN
nb["make_experiment_id"] = notebook_make_experiment_id


# ---------------------------------------------------------------------------
# 4. Save and print the results
# ---------------------------------------------------------------------------
per_seed = pd.DataFrame(rows)
per_seed.to_csv("results/projection_ablation_per_seed.csv", index=False)

columns = ["val_macro_f1", "test_macro_f1", "test_accuracy", "affected_individuals_correct"]
summary = per_seed.groupby(["model", "projection"])[columns].agg(["mean", "std"])
summary.to_csv("results/projection_ablation_summary.csv")
print(summary.round(4).to_string())
