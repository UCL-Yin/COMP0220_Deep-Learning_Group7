"""Resumable frozen ImageNet ResNet18 feature cache shared by every model."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

from .common import energy_config, read_json, sha256, write_json
from .tracking import RunTracker


class ImageInputs(Dataset):
    def __init__(self, root, audit, identifiers, transform):
        self.root, self.audit, self.identifiers, self.transform = root, audit, identifiers, transform

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, position):
        image_id = self.identifiers[position]
        with Image.open(self.root / "data/raw/images" / self.audit[image_id]["image_path"]) as image:
            result = self.transform(image.convert("RGB"))
        return result


def cache_features(root: Path, batch_size=64, threads=4, num_workers=0):
    root = root.resolve()
    torch.set_num_threads(threads)
    torch.hub.set_dir(str(root / "data/weights"))
    # Download pretrained resources separately, not as model-development runtime.
    weights = ResNet18_Weights.IMAGENET1K_V1
    weight_path = root / "data/weights/checkpoints" / weights.url.rsplit("/", 1)[-1]
    if not weight_path.exists():
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(weight_path), hash_prefix="f37072fd", progress=False)
    if not sha256(weight_path).startswith("f37072fd"):
        raise ValueError("ResNet18 weight checksum mismatch")
    audit = read_json(root / "data/processed/image_audit.json")
    identifiers = sorted(image_id for image_id, value in audit.items() if value["valid"])
    spec = {"encoder": "resnet18", "weights": "IMAGENET1K_V1", "weights_sha256": sha256(weight_path),
            "frozen": True, "eval_mode": True, "dimension": 512, "dtype": "float32", "torch": torch.__version__,
            "torchvision": torchvision.__version__, "transform": repr(weights.transforms()),
            "image_audit_sha256": sha256(root / "data/processed/image_audit.json"), "images": len(identifiers)}
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected_index = {key: i for i, key in enumerate(identifiers)}
    directory = root / "data/cache/resnet18"
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "metadata.json"
    feature_path = directory / "features.npy"
    done_path = directory / "completed.npy"
    metadata = {**spec, "signature": signature, "status": "incomplete"}
    if metadata_path.exists():
        existing = read_json(metadata_path)
        if existing["signature"] != signature:
            raise ValueError("Cache source/encoder configuration changed. Preserve old cache separately before regenerating.")
        if existing["status"] == "complete" and feature_path.exists():
            if sha256(feature_path) != existing["features_sha256"]:
                raise ValueError("Completed feature cache hash mismatch")
            index_path = directory / "index.json"
            if not index_path.exists() or sha256(index_path) != existing["index_sha256"] or read_json(index_path) != expected_index:
                raise ValueError("Completed cache index mismatch; image-feature identities are not trustworthy")
            print(f"Reused complete cache: {len(identifiers)} x 512; no model run", flush=True)
            return existing
    write_json(metadata_path, metadata)
    write_json(directory / "index.json", expected_index)
    if feature_path.exists():
        features = np.load(feature_path, mmap_mode="r+")
        if features.shape != (len(identifiers), 512) or features.dtype != np.float32:
            raise ValueError("Invalid partial feature cache")
        done = np.load(done_path) if done_path.exists() else np.zeros(len(identifiers), dtype=bool)
        if done.shape != (len(identifiers),) or done.dtype != np.bool_:
            raise ValueError("Invalid completed mask; expected one Boolean per cache image")
    else:
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32, shape=(len(identifiers), 512))
        done = np.zeros(len(identifiers), dtype=bool)
    remaining = np.flatnonzero(~done)
    record = {"part": "A/B", "task": "shared_image_features", "model": "ResNet18-ImageNet-frozen", "seed": 0,
              "stage": "development", "run_type": "exploratory", "device": "cpu", "batch_size": batch_size,
              "examples_processed": 0, "planned_examples": len(remaining), "dataset_fraction": len(remaining) / len(identifiers),
              "purpose": "Group-generated frozen features, including validation/test images without fitting or labels",
              "cache_used": bool(done.any()), "cpu_threads": threads}
    with RunTracker(root / "logs/environment", record, config=energy_config(root)) as tracker:
        model = resnet18(weights=weights)
        model.fc = nn.Identity()
        model.requires_grad_(False)
        model.eval()
        assert not any(parameter.requires_grad for parameter in model.parameters())
        inputs = ImageInputs(root, audit, [identifiers[i] for i in remaining], weights.transforms())
        loader = DataLoader(inputs, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        start = time.perf_counter()
        offset = 0
        with torch.inference_mode():
            for batch_number, images in enumerate(loader):
                output = model(images).cpu().numpy()
                if output.shape != (len(images), 512) or not np.isfinite(output).all():
                    raise ValueError("Non-finite or incorrectly shaped encoder output")
                positions = remaining[offset:offset + len(images)]
                features[positions] = output
                features.flush()
                done[positions] = True
                temporary_done = done_path.with_suffix(".tmp.npy")
                np.save(temporary_done, done)
                temporary_done.replace(done_path)
                offset += len(images)
                if batch_number % 10 == 0 or offset == len(remaining):
                    elapsed = time.perf_counter() - start
                    print(f"Features {int(done.sum())}/{len(done)}; this run {offset / max(elapsed, .001):.1f} images/s", flush=True)
                tracker.update(examples_processed=offset)
        if int(done.sum()) != len(identifiers) or not np.isfinite(features).all():
            raise RuntimeError("Feature cache did not complete")
        metadata.update(status="complete", completed_images=int(done.sum()), features_sha256=sha256(feature_path),
                        index_sha256=sha256(directory / "index.json"), bytes=feature_path.stat().st_size,
                        extraction_seconds=time.perf_counter() - start, threads=threads, batch_size=batch_size)
        write_json(metadata_path, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    cache_features(args.root, args.batch_size, args.threads, args.num_workers)


if __name__ == "__main__":
    main()
