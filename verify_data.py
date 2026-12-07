"""Check that the downloaded data is exactly the data the results were produced with (docs/DATA_PROTOCOL.md).

Checks the SHA-256 and row count of the six split files, the label counts, and that every image the
splits refer to is on disk. Reads files only: no training, a few seconds of CPU.
Usage (from the repository root, after the notebook has downloaded the data):  python verify_data.py
"""
import csv
import hashlib
from collections import Counter
from pathlib import Path

SPLIT_DIR = Path("data/raw/crisismmd_datasplit_agreed_label")
IMAGE_ROOT = Path("data/raw/CrisisMMD_v2.0")

# file name -> (rows without the header, SHA-256).
# The three informative files are byte-identical to the ones pinned in Ian's pipeline (branch Ian_work_1129).
# Ian's humanitarian files come from the author repository and still have the eight original labels;
# ours come from the official release, where the labels are already merged into five classes.
EXPECTED_FILES = {
    "task_informative_text_img_agreed_lab_train.tsv": (9601, "e87dae90a02ec96143e52d035346fc0bf0b960dc3560885983fd01b4a961891d"),
    "task_informative_text_img_agreed_lab_dev.tsv": (1573, "34f70342ec8d71c9ac39385c05e891cc7fa46f245105bb20263720450987cf77"),
    "task_informative_text_img_agreed_lab_test.tsv": (1534, "5937b90fc5459fbbb63ea3da7877768d14248d00f5d7b2f9d648cbebe5b21faf"),
    "task_humanitarian_text_img_agreed_lab_train.tsv": (6126, "c45357a5d3de16a20255b12922f713bc7c6db10ec162783beaae0f015cb1f4d9"),
    "task_humanitarian_text_img_agreed_lab_dev.tsv": (998, "825ac004c5caa8dd1eebd5643f2a3bf4c73b7b4e14887fe3700cf2874f9c9c00"),
    "task_humanitarian_text_img_agreed_lab_test.tsv": (955, "bf2ea367ed48e91e68525daa1ace8fd49535d170bcad116e0214e468b958f6a3"),
}

# Part B label counts (train, dev, test); they match Ian's counts after his eight-to-five mapping
EXPECTED_HUMANITARIAN_LABELS = {
    "affected_individuals": (71, 9, 9),
    "infrastructure_and_utility_damage": (612, 80, 81),
    "rescue_volunteering_or_donation_effort": (912, 149, 126),
    "other_relevant_information": (1279, 239, 235),
    "not_humanitarian": (3252, 521, 504),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def main():
    problems = []

    for name, (expected_rows, expected_hash) in EXPECTED_FILES.items():
        path = SPLIT_DIR / name
        if not path.exists():
            problems.append(f"missing: {path}")
            continue
        rows = read_rows(path)
        if len(rows) != expected_rows:
            problems.append(f"{name}: {len(rows)} rows, expected {expected_rows}")
        if sha256(path) != expected_hash:
            problems.append(f"{name}: SHA-256 differs from the pinned value")

    for position, split in enumerate(["train", "dev", "test"]):
        path = SPLIT_DIR / f"task_humanitarian_text_img_agreed_lab_{split}.tsv"
        if path.exists():
            counts = Counter(row["label"] for row in read_rows(path))
            expected = {label: counts_by_split[position] for label, counts_by_split in EXPECTED_HUMANITARIAN_LABELS.items()}
            if counts != expected:
                problems.append(f"Part B {split} label counts differ: {dict(counts)}")

    image_paths = set()
    for path in SPLIT_DIR.glob("task_*_agreed_lab_*.tsv"):
        image_paths.update(row["image"] for row in read_rows(path))
    missing_images = [p for p in sorted(image_paths) if not (IMAGE_ROOT / p).exists()]
    if missing_images:
        problems.append(f"{len(missing_images)} of {len(image_paths)} images are missing, e.g. {missing_images[0]}")

    print(f"Checked 6 split files and {len(image_paths):,} image files.")
    if problems:
        print("PROBLEMS:")
        for problem in problems:
            print(" -", problem)
        raise SystemExit(1)
    print("All checks passed: the data matches the pinned files.")


if __name__ == "__main__":
    main()
