"""Validate source images once and create identical samples for all modalities."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageFile

from .common import TASKS, HUMANITARIAN_MERGE, energy_config, sha256, source_rows, write_json, write_jsonl
from .dataset import build_vocabulary, save_vocabulary
from .tracking import RunTracker


def validate_image(path: Path) -> dict:
    """Strict decode, not extension-only checking or silent truncated recovery."""
    if not path.is_file():
        return {"valid": False, "reason": "missing_image"}
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            image.convert("RGB").load()
        if min(width, height) < 1:
            raise ValueError("Non-positive image dimension")
        return {"valid": True, "width": width, "height": height, "sha256": sha256(path), "bytes": path.stat().st_size}
    except Exception as error:
        return {"valid": False, "reason": "invalid_image", "detail": f"{type(error).__name__}: {error}"}


def overlap_report(rows, checks):
    report = {}
    for task in TASKS:
        subsets = {s: [r for r in rows if r["task"] == task and r["split"] == s] for s in ("train", "dev", "test")}
        values = {}
        for first, second in combinations(subsets, 2):
            entry = {}
            for field in ("tweet_id", "image_id"):
                intersection = sorted({r[field] for r in subsets[first]} & {r[field] for r in subsets[second]})
                entry[field] = {"count": len(intersection), "ids": intersection}
            def hashes(split):
                return {checks[r["image_id"]]["sha256"] for r in subsets[split] if checks[r["image_id"]]["valid"]}
            intersection = sorted(hashes(first) & hashes(second))
            entry["exact_image_sha256"] = {"count": len(intersection), "hashes": intersection}
            values[f"{first}__{second}"] = entry
        report[task] = values
    return report


def prepare(root: Path, workers: int = 4):
    root = root.resolve()
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("Strict image validation requires LOAD_TRUNCATED_IMAGES=False")
    rows = source_rows(root)
    paths = {}
    for row in rows:
        key = row["image_id"]
        if key in paths and paths[key] != row["image_path"]:
            raise ValueError(f"One image_id maps to multiple paths: {key}")
        paths[key] = row["image_path"]
    # A temporary network/download failure is not an exclusion policy.
    missing = [value for value in paths.values() if not (root / "data/raw/images" / value).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} source images not downloaded. Run download again before preparing; no rows excluded.")
    metadata = {"part": "A/B", "task": "shared_preparation", "model": "none", "seed": None,
                "stage": "development", "run_type": "debug", "device": "cpu",
                "examples_processed": len(paths), "dataset_fraction": 1.0,
                "purpose": "Strict image validation, common exclusions, manifests, training-only vocabulary"}
    with RunTracker(root / "logs/environment", metadata, config=energy_config(root)) as tracker:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = pool.map(validate_image, [root / "data/raw/images" / p for p in paths.values()])
            checks = {key: result for key, result in zip(paths, outcomes)}
        for key, result in checks.items():
            result["image_path"] = paths[key]
        write_json(root / "data/processed/image_audit.json", checks)
        exclusions = [{**row, **checks[row["image_id"]]} for row in rows if not checks[row["image_id"]]["valid"]]
        write_jsonl(root / "data/processed/exclusions.jsonl", exclusions)
        kept = [row for row in rows if checks[row["image_id"]]["valid"]]
        report = {"schema_version": 1, "source": "author-published agreed-label TSVs",
                  "humanitarian_label_mapping": HUMANITARIAN_MERGE,
                  "exclusion_policy": "Exclude unreadable images for every modality in the same task; preserve all official memberships and row order. Missing downloads block preparation.",
                  "unique_source_images": len(paths), "valid_unique_images": sum(r["valid"] for r in checks.values()),
                  "excluded_sample_rows": len(exclusions), "tasks": {}, "source_sha256": {},
                  "overlap_policy": "Audit and disclose existing official split overlap; do not silently re-split or de-duplicate."}
        for task, spec in TASKS.items():
            task_report = {}
            for split, expected in spec["counts"].items():
                subset = [r for r in kept if r["task"] == task and r["split"] == split]
                path = root / "data/processed" / task / f"{split}.jsonl"
                write_jsonl(path, subset)
                pair_ids = [(r["tweet_id"], r["image_id"]) for r in subset]
                if len(pair_ids) != len(set(pair_ids)):
                    raise ValueError(f"Duplicate pair IDs in official {task}/{split}; review source")
                task_report[split] = {"source_count": expected, "retained_count": len(subset),
                                      "excluded_count": expected - len(subset), "labels": dict(Counter(r["label"] for r in subset)),
                                      "manifest_sha256": sha256(path)}
                original = root / "data/raw/annotations" / f"task_{spec['source']}_text_img_agreed_lab_{split}.tsv"
                report["source_sha256"][original.name] = sha256(original)
                if split == "train":
                    vocabulary = build_vocabulary(subset, max_size=20000, max_length=64)
                    save_vocabulary(vocabulary, root / "data/processed" / task / "vocabulary.json")
                    task_report["vocabulary_size"] = len(vocabulary["token_to_id"])
            report["tasks"][task] = task_report
        report["split_overlap"] = overlap_report(kept, checks)
        write_json(root / "reports/data_audit.json", report)
        tracker.update(excluded_samples=len(exclusions), valid_images=report["valid_unique_images"], cache_checkpoint_used=False)
        print(f"Prepared {len(kept)} task/sample rows, {report['valid_unique_images']} unique images, {len(exclusions)} exclusions", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.root, args.workers)


if __name__ == "__main__":
    main()
