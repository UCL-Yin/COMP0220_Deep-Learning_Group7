from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

TASKS = {
    "A": {"source": "informative", "counts": {"train": 9601, "dev": 1573, "test": 1534},
          "labels": ["not_informative", "informative"]},
    "B": {"source": "humanitarian", "counts": {"train": 6126, "dev": 998, "test": 955},
          "labels": ["affected_individuals", "infrastructure_and_utility_damage",
                     "rescue_volunteering_or_donation_effort", "other_relevant_information", "not_humanitarian"]},
}

HUMANITARIAN_MERGE = {
    "injured_or_dead_people": "affected_individuals",
    "missing_or_found_people": "affected_individuals",
    "vehicle_damage": "infrastructure_and_utility_damage",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def source_rows(root: Path):
    """Read IDs directly as strings; never round-trip through floating point."""
    rows = []
    for task, spec in TASKS.items():
        for split, expected in spec["counts"].items():
            name = f"task_{spec['source']}_text_img_agreed_lab_{split}.tsv"
            path = root / "data/raw/annotations" / name
            with path.open(encoding="utf-8-sig", newline="") as handle:
                subset = list(csv.DictReader(handle, delimiter="\t"))
            if len(subset) != expected:
                raise ValueError(f"{name}: expected {expected} official rows, found {len(subset)}")
            for position, row in enumerate(subset):
                if not row["tweet_id"].isdigit() or not row["image_id"].startswith(row["tweet_id"] + "_"):
                    raise ValueError(f"Invalid string identifier in {name}:{position + 2}")
                raw_label = row["label"]
                label = HUMANITARIAN_MERGE.get(raw_label, raw_label) if task == "B" else raw_label
                if label not in spec["labels"]:
                    raise ValueError(f"Unknown {task} label: {raw_label}")
                image_path = Path(row["image"])
                if image_path.is_absolute() or ".." in image_path.parts:
                    raise ValueError("Unsafe source image path")
                rows.append({"task": task, "split": split, "source_row": position,
                             "event_name": row["event_name"], "tweet_id": row["tweet_id"],
                             "image_id": row["image_id"], "tweet_text": row["tweet_text"],
                             "image_path": image_path.as_posix(), "label": label, "original_label": raw_label})
    return rows


def energy_config(root: Path):
    return read_json(root / "configs/environment.json")
