"""Download the author's exact agreed-label splits and QCRI's matching images.

Downloads are outside the model-development energy boundary. No failed download
is an exclusion decision: every failure is retained and makes this command fail.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

AUTHOR_REVISION = "8862149a36f485f980cfd6ac719cba65e296647c"
IMAGE_REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
AUTHOR_BASE = f"https://raw.githubusercontent.com/firojalam/multimodal_social_media/{AUTHOR_REVISION}"
IMAGE_BASE = f"https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/{IMAGE_REVISION}"
SPLITS = {
    "task_informative_text_img_agreed_lab_train.tsv": (9601, "e87dae90a02ec96143e52d035346fc0bf0b960dc3560885983fd01b4a961891d"),
    "task_informative_text_img_agreed_lab_dev.tsv": (1573, "34f70342ec8d71c9ac39385c05e891cc7fa46f245105bb20263720450987cf77"),
    "task_informative_text_img_agreed_lab_test.tsv": (1534, "5937b90fc5459fbbb63ea3da7877768d14248d00f5d7b2f9d648cbebe5b21faf"),
    "task_humanitarian_text_img_agreed_lab_train.tsv": (6126, "d4a1f6acc4a70355a23932c1b5a3ea16d26875a2f22bb12da9888045efd06b61"),
    "task_humanitarian_text_img_agreed_lab_dev.tsv": (998, "419808df9078bf62d0ca0ef8118e7b983c4366c6afe8ce7bd16556a79f7e29a8"),
    "task_humanitarian_text_img_agreed_lab_test.tsv": (955, "9261417c712da9de927ea33e4a361c5647b33ef091dc87284ec905b62fadbfc5"),
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_bytes(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _atomic_json(path: Path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _safe_path(directory: Path, relative: str):
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe source path: {relative!r}")
    target = directory.joinpath(*parts.parts).resolve()
    if not target.is_relative_to(directory.resolve()):
        raise ValueError(f"Source path escaped download directory: {relative!r}")
    return target


def _fetch(url: str, attempts=5):
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": "CrisisMMD-coursework-data-preparation/1.0"})
            with urlopen(request, timeout=60) as response:
                data = response.read()
                expected = response.headers.get("Content-Length")
                if expected is not None and len(data) != int(expected):
                    raise IOError(f"Incomplete response: {len(data)} of {expected} bytes")
                if not data:
                    raise IOError("Empty response")
                return data
        except Exception as error:
            if isinstance(error, HTTPError) and error.code in (400, 401, 403, 404):
                raise
            if attempt == attempts - 1:
                raise
            delay = 2 ** attempt
            if isinstance(error, HTTPError) and error.code == 429:
                retry_after = error.headers.get("Retry-After", "")
                delay = max(delay, min(120, int(retry_after))) if retry_after.isdigit() else max(delay, 15)
            time.sleep(delay)


def download(root, workers=12):
    """Return a provenance manifest after all required files are downloaded.

    Existing images are reused only when their bytes match a previously saved
    SHA-256. An interrupted run can be restarted with the same command.
    """
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    root = Path(root).resolve()
    raw = root / "data" / "raw"
    annotation_dir = raw / "annotations"
    image_dir = raw / "images"
    manifest_path = raw / "download_manifest.json"
    raw.mkdir(parents=True, exist_ok=True)
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if previous and not previous.get("complete"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        _atomic_json(raw / "download_attempts" / f"{stamp}.json", previous)
    previous_images = previous.get("images", {}) if previous.get("image_revision") == IMAGE_REVISION else {}
    manifest = {
        "schema_version": 1,
        "started_at_utc": _now(),
        "author_repository": "https://github.com/firojalam/multimodal_social_media",
        "author_revision": AUTHOR_REVISION,
        "image_repository": "https://huggingface.co/datasets/QCRI/CrisisMMD",
        "image_revision": IMAGE_REVISION,
        "original_archive_url": "https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz",
        "original_splits_url": "https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip",
        "annotations": {}, "images": {}, "failures": [], "complete": False,
        "scope": "Unique images referenced by compulsory A/B agreed-label splits only",
        "license": "cc-by-nc-sa-4.0 (QCRI dataset card)",
    }
    image_paths = set()
    for name, (expected_count, expected_sha) in SPLITS.items():
        path = annotation_dir / name
        url = f"{AUTHOR_BASE}/data/task_data/{name}"
        data = path.read_bytes() if path.exists() else b""
        if _sha(data) != expected_sha:
            data = _fetch(url)
            if _sha(data) != expected_sha:
                raise ValueError(f"Source checksum mismatch: {name}")
            _atomic_bytes(path, data)
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t"))
        if len(rows) != expected_count:
            raise ValueError(f"Wrong official split count: {name}: {len(rows)} != {expected_count}")
        image_paths.update(row["image"] for row in rows)
        manifest["annotations"][name] = {"url": url, "bytes": len(data), "sha256": expected_sha, "rows": len(rows)}
    # Preserve source documents with pinned revisions. No author implementation
    # code is copied, and no licence for such code is inferred from the data.
    sources = raw / "sources"
    for name, url in {
        "author_README.md": f"{AUTHOR_BASE}/README.md",
        "QCRI_dataset_README.md": f"{IMAGE_BASE}/README.md",
        "CC-BY-NC-SA-4.0.txt": "https://raw.githubusercontent.com/creativecommons/creativecommons.org/7f5253347532fc0cb6cf51d78a7085d081fb4216/docroot/legalcode/by-nc-sa_4.0.txt",
    }.items():
        destination = sources / name
        if not destination.exists():
            _atomic_bytes(destination, _fetch(url))
    _atomic_json(sources / "source_meta.json", {k: v for k, v in manifest.items() if k not in ("images", "failures")})
    manifest["expected_unique_images"] = len(image_paths)
    _atomic_json(manifest_path, manifest)
    print(f"Verified 6 official splits. Required unique images: {len(image_paths)}", flush=True)
    # Materialize and verify directories before concurrent resolution/writes.
    # This also avoids Windows path-resolution races while parents are created.
    image_dir.mkdir(parents=True, exist_ok=True)
    for relative in sorted(image_paths):
        _safe_path(image_dir, relative).parent.mkdir(parents=True, exist_ok=True)

    def get_image(relative):
        target = _safe_path(image_dir, relative)
        url = f"{IMAGE_BASE}/{relative}"
        known = previous_images.get(relative)
        if target.exists() and known:
            payload = target.read_bytes()
            if len(payload) == known.get("bytes") and _sha(payload) == known.get("sha256"):
                return relative, {**known, "reused_this_run": True}
        payload = _fetch(url)
        _atomic_bytes(target, payload)
        time.sleep(0.025)
        return relative, {"url": url, "bytes": len(payload), "sha256": _sha(payload), "reused_this_run": False}

    completed = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(get_image, relative): relative for relative in sorted(image_paths)}
            for future in as_completed(futures):
                relative = futures[future]
                try:
                    key, metadata = future.result()
                    manifest["images"][key] = metadata
                except Exception as error:
                    manifest["failures"].append({"image_path": relative, "error_type": type(error).__name__, "error": str(error)})
                completed += 1
                if completed % 100 == 0 or completed == len(futures):
                    manifest["updated_at_utc"] = _now()
                    _atomic_json(manifest_path, manifest)
                    print(f"Downloads checked {completed}/{len(futures)}; failures={len(manifest['failures'])}", flush=True)
    finally:
        manifest["finished_at_utc"] = _now()
        manifest["complete"] = len(manifest["images"]) == len(image_paths) and not manifest["failures"]
        manifest["total_image_bytes"] = sum(item["bytes"] for item in manifest["images"].values())
        _atomic_json(manifest_path, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"Download incomplete: {len(manifest['failures'])} failed files. See {manifest_path}. Retry the same command; do not treat network failures as exclusions.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    manifest = download(args.root, args.workers)
    print(f"Complete: {manifest['expected_unique_images']} images, {manifest['total_image_bytes']} bytes", flush=True)


if __name__ == "__main__":
    main()
