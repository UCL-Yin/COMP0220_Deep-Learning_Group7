"""Verify the experiment inventory and replay selected checkpoints on CPU without writing outputs."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dataset import LABELS, load_features, load_task, tokenize
from energy import Run
from models import Classifier, PART_MODELS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inventory(root):
    results = root/"results"
    manifest = load_json(results/"configs"/"experiment.json")
    for name, expected in manifest["inputs"].items():
        if digest(root/"data"/name.replace("\\", "/")) != expected:
            raise ValueError(f"Input checksum differs for {name}")
    check_count = 0
    for part, families in PART_MODELS.items():
        for family in families:
            for seed in ((0,) if family == "majority" else (0, 1, 2)):
                key = f"{part}__{family}__{seed}"
                metrics = load_json(results/"metrics"/f"{key}.json")
                prediction = results/"predictions"/f"{key}.csv"
                if digest(prediction) != metrics["predictions_sha256"]:
                    raise ValueError(f"Prediction checksum differs for {key}")
                if family != "majority":
                    checkpoint = results/"checkpoints"/f"{key}.pt"
                    if digest(checkpoint) != metrics["checkpoint_sha256"]:
                        raise ValueError(f"Checkpoint checksum differs for {key}")
                check_count += 1
    return check_count


@torch.inference_mode()
def verify_replay(root):
    results = root/"results"
    selection = load_json(results/"selection.json")["parts"]
    index, features = load_features(root/"data")
    replayed = 0
    largest_delta = 0.
    for part, task in (("A", "binary"), ("B", "five"), ("C", "binary")):
        family = selection[part]["selected_model"]
        seed = selection[part]["models"][family]["median_seed"]
        key = f"{part}__{family}__{seed}"
        rows = load_task(root/"data", task)["test"]
        samples = {r["image_id"]: r for i, r in enumerate(rows)
                   if i % 113 == 0 or r["label"] == "affected_individuals"}
        with (results/"predictions"/f"{key}.csv").open(encoding="utf-8", newline="") as handle:
            expected = [r for r in csv.DictReader(handle) if r["split"] == "test" and r["image_id"] in samples]
        vocab = load_json(results/"configs"/f"{task}_vocab.json")
        classes = LABELS[task]
        metadata = load_json(results/"metrics"/f"{key}.json")
        if family == "majority":
            probabilities = np.tile(metadata["training_class_prior"], (len(expected), 1))
        else:
            model = Classifier(part, family, len(vocab), len(classes))
            weights = torch.load(results/"checkpoints"/f"{key}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(weights["state_dict"])
            model.eval()
            cap = metadata["config"]["max_tokens"]
            tokens = torch.zeros(len(expected), cap, dtype=torch.long)
            lengths, visual, availability = [], [], []
            for i, row in enumerate(expected):
                source = samples[row["image_id"]]
                ids = [vocab.get(t, 1) for t in tokenize(source["text"])[:cap]] or [1]
                tokens[i, :len(ids)] = torch.tensor(ids)
                lengths.append(len(ids))
                visual.append(features[index[row["image_id"]]])
                availability.append([float(row["text_available"]), float(row["image_available"])])
            probabilities = model(tokens, torch.tensor(lengths), torch.from_numpy(np.stack(visual)),
                                  torch.tensor(availability)).softmax(1).numpy()
        reference = np.array([[float(r["p_"+label]) for label in classes] for r in expected])
        delta = float(np.abs(reference-probabilities).max())
        if not np.allclose(reference, probabilities, atol=2e-4, rtol=1e-4):
            raise ValueError(f"CPU probability replay differs for {key}, worst delta {delta}")
        replayed += len(expected)
        largest_delta = max(largest_delta, delta)
    return replayed, largest_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-id", help="Register this verification in an energy ledger.")
    parser.add_argument("--run-dir", type=Path, help="Optional external ledger for validating a clean clone.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    job = Run(args.run_id, part="A/B/C", task="both", model="release-replay", seed=None,
              stage="evaluation", activity="evaluation", device="cpu",
              purpose="Verify package checksums and replay selected probabilities independently on CPU",
              cache="Delivered classification checkpoints and frozen image features",
              run_dir=args.run_dir or args.root/"results"/"runs") if args.run_id else nullcontext()
    with job as record:
        inventory = verify_inventory(args.root)
        pairs, delta = verify_replay(args.root)
        if record:
            record.update(examples_processed=pairs, max_absolute_probability_error=delta)
    print(f"Verified {inventory} result sets. CPU replay checked {pairs} input-condition rows. "
          f"Maximum absolute probability difference {delta:.3g}.")


if __name__ == "__main__":
    main()

