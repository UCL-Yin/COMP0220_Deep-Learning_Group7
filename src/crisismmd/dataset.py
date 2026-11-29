"""Training-only text vocabulary and ID-aligned frozen-feature datasets."""

from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


PAD_ID = 0
UNK_ID = 1
TOKENIZER_VERSION = "regex-v1"
_TOKEN_PATTERN = re.compile(r"<url>|<user>|[\w]+(?:['’][\w]+)*|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode text; normalize URLs/mentions; preserve punctuation."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"(?<!\w)@[\w]+", " <user> ", text)
    return _TOKEN_PATTERN.findall(text)


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_vocabulary(
    train_rows: Iterable[Mapping[str, Any]],
    min_freq: int = 1,
    max_size: int = 20000,
    max_length: int = 64,
) -> dict[str, Any]:
    """Fit only training rows; max_size includes the two reserved tokens.

    Explicit split fields are checked. Callers supplying rows without split
    fields are responsible for passing only the official training manifest.
    Frequency ties use lexical order so input order cannot alter token IDs.
    """
    if min_freq < 1 or max_size < 2 or max_length < 1:
        raise ValueError("min_freq/max_length must be positive and max_size >= 2.")
    counts: Counter[str] = Counter()
    fingerprint = hashlib.sha256()
    count = 0
    for row in train_rows:
        if row.get("split", "train") != "train":
            raise ValueError("Vocabulary fitting accepts training rows only.")
        tokens = tokenize(row["tweet_text"])
        counts.update(tokens)
        fingerprint.update(json.dumps(
            [row.get("tweet_id"), row.get("image_id"), str(row["tweet_text"])],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8") + b"\n")
        count += 1
    if count == 0:
        raise ValueError("Cannot fit a vocabulary on an empty training set.")
    ordered = sorted(
        ((token, frequency) for token, frequency in counts.items() if frequency >= min_freq),
        key=lambda item: (-item[1], item[0]),
    )
    token_to_id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    token_to_id.update({token: index + 2 for index, (token, _) in enumerate(ordered[:max_size - 2])})
    return {
        "schema_version": 1, "tokenizer": TOKENIZER_VERSION,
        "fit_split": "train", "fit_examples": count,
        "training_rows_sha256": fingerprint.hexdigest(),
        "min_freq": min_freq, "max_size": max_size,
        "max_length": max_length, "token_to_id": token_to_id,
    }


def _validate_vocabulary(vocabulary: Mapping[str, Any]) -> None:
    if vocabulary.get("fit_split") != "train" or vocabulary.get("tokenizer") != TOKENIZER_VERSION:
        raise ValueError("Vocabulary must identify training-only fitting and the supported tokenizer.")
    mapping = vocabulary["token_to_id"]
    if mapping.get("<PAD>") != PAD_ID or mapping.get("<UNK>") != UNK_ID:
        raise ValueError("Vocabulary reserved IDs must be PAD=0 and UNK=1.")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Vocabulary IDs must be unique contiguous integers.")


def save_vocabulary(vocabulary: Mapping[str, Any], path: str | Path) -> None:
    _validate_vocabulary(vocabulary)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocabulary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_vocabulary(path: str | Path) -> dict[str, Any]:
    vocabulary = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_vocabulary(vocabulary)
    return vocabulary


def encode_text(text: str, vocabulary: Mapping[str, Any], max_length: int = 64) -> tuple[list[int], int]:
    if max_length < 1:
        raise ValueError("max_length must be positive.")
    mapping = vocabulary["token_to_id"]
    tokens = tokenize(text)[:max_length]
    ids = [mapping.get(token, UNK_ID) for token in tokens] or [UNK_ID]
    length = len(ids)
    return ids + [PAD_ID] * (max_length - length), length


class CrisisDataset(Dataset):
    """One official task/split manifest, with the same examples for all models.

    ``rows`` preserves string identifiers and all source metadata. Feature
    lookup uses image_id rather than the manifest row number. Set
    require_images=False for a text-only run without a downloaded cache; this
    never changes which rows are included and supplies unused zero features.
    """

    def __init__(
        self,
        manifest_path_or_rows: str | Path | Iterable[Mapping[str, Any]],
        vocabulary: str | Path | Mapping[str, Any],
        label_names: Sequence[str],
        features_path: str | Path | None = None,
        feature_index_path: str | Path | Mapping[str, int] | None = None,
        max_length: int = 64,
        require_images: bool = True,
    ) -> None:
        self.rows = read_manifest(manifest_path_or_rows) if isinstance(manifest_path_or_rows, (str, Path)) else [dict(row) for row in manifest_path_or_rows]
        self.vocabulary = load_vocabulary(vocabulary) if isinstance(vocabulary, (str, Path)) else dict(vocabulary)
        _validate_vocabulary(self.vocabulary)
        self.label_names = list(label_names)
        if len(self.label_names) < 2 or len(set(self.label_names)) != len(self.label_names):
            raise ValueError("label_names must contain at least two distinct labels.")
        self.label_to_id = {label: index for index, label in enumerate(self.label_names)}
        if max_length < 1:
            raise ValueError("max_length must be positive.")
        self.max_length = max_length
        self._closed = False
        self.features = None
        self.feature_index: dict[str, int] = {}
        if (features_path is None) != (feature_index_path is None):
            raise ValueError("Supply both feature array and index, or neither.")
        if features_path is not None:
            self.features = np.load(features_path, mmap_mode="r", allow_pickle=False)
            if self.features.ndim != 2 or self.features.shape[1] != 512:
                raise ValueError("Expected a cached feature matrix with shape [images, 512].")
            if not np.issubdtype(self.features.dtype, np.floating):
                raise ValueError("Image features must have a floating-point dtype.")
            self.feature_index = dict(feature_index_path) if isinstance(feature_index_path, Mapping) else json.loads(Path(feature_index_path).read_text(encoding="utf-8"))
        elif require_images:
            raise ValueError("Image features are required; prepare the frozen-feature cache first.")
        sequences, lengths, labels, feature_rows = [], [], [], []
        seen_pairs: set[tuple[str, str]] = set()
        for row in self.rows:
            if not isinstance(row.get("tweet_id"), str) or not isinstance(row.get("image_id"), str):
                raise ValueError("tweet_id and image_id must remain strings.")
            pair = (row["tweet_id"], row["image_id"])
            if pair in seen_pairs:
                raise ValueError(f"Duplicate tweet/image pair in manifest: {pair}.")
            seen_pairs.add(pair)
            if row["label"] not in self.label_to_id:
                raise ValueError(f"Unknown task label: {row['label']!r}.")
            ids, length = encode_text(row["tweet_text"], self.vocabulary, max_length)
            sequences.append(ids)
            lengths.append(length)
            labels.append(self.label_to_id[row["label"]])
            if self.features is not None:
                image_id = row["image_id"]
                if image_id not in self.feature_index:
                    raise ValueError(f"Cache has no feature for image_id {image_id}.")
                feature_row = self.feature_index[image_id]
                if isinstance(feature_row, bool) or not isinstance(feature_row, int) or not 0 <= feature_row < len(self.features):
                    raise ValueError(f"Invalid cache row for image_id {image_id}.")
                feature_rows.append(feature_row)
        self.input_ids = torch.tensor(sequences, dtype=torch.long).reshape(-1, max_length)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.feature_rows = feature_rows

    def __len__(self) -> int:
        return len(self.rows)

    def close(self) -> None:
        """Release the read-only mmap explicitly, including on Windows."""
        features = getattr(self, "features", None)
        mmap = getattr(features, "_mmap", None)
        if mmap is not None:
            mmap.close()
        self.features = None
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Cannot reopen a closed dataset; construct a new instance.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        # Constructor validation can fail after opening a cache. Avoid leaving
        # that file locked, while keeping destruction safe during shutdown.
        try:
            self.close()
        except (AttributeError, OSError):
            pass

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self._closed:
            raise RuntimeError("Dataset has been closed.")
        if self.features is None:
            image_features = torch.zeros(512, dtype=torch.float32)
        else:
            # Copy one row: avoids exposing a read-only mmap as a writable tensor.
            image_features = torch.from_numpy(np.array(self.features[self.feature_rows[index]], dtype=np.float32, copy=True))
            if not torch.isfinite(image_features).all():
                raise ValueError(f"Nonfinite cached feature for image_id {self.rows[index]['image_id']}.")
        return {
            "input_ids": self.input_ids[index], "lengths": self.lengths[index],
            "image_features": image_features, "labels": self.labels[index],
            "index": torch.tensor(index, dtype=torch.long),
        }
