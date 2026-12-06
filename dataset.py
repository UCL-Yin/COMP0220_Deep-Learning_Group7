"""Read the authors' agreed-label release in published order and encode its text."""

from collections import Counter
import csv
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import unicodedata

import numpy as np


SPLITS = ('train', 'dev', 'test')
RELEASE_TASK = {'binary': 'informative', 'five': 'humanitarian'}
LABELS = {'binary': ('not_informative', 'informative'),
          'five': ('affected_individuals', 'infrastructure_and_utility_damage',
                   'rescue_volunteering_or_donation_effort', 'other_relevant_information',
                   'not_humanitarian')}
# Ofli, Alam and Imran (2020), section 3, describe these two class consolidations.
MERGED = {'injured_or_dead_people': 'affected_individuals',
          'missing_or_found_people': 'affected_individuals',
          'vehicle_damage': 'infrastructure_and_utility_damage'}
PAD, UNK = 0, 1
TOKENIZER_VERSION = 'crisis-words-v1'
LINK = re.compile(r'https?://\S+|www\.\S+', re.I)
MENTION = re.compile(r'(?<![\w@])@[a-zA-Z0-9_]+')
HASHTAG = re.compile(r'(?<!\w)#(\w+)')
CAMEL_BOUNDARY = re.compile(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
WORD = re.compile(r"<url>|<user>|[^\W_]+(?:'[^\W_]+)*")


def split_path(data_root, task, split):
    return Path(data_root) / 'agreed' / f'task_{RELEASE_TASK[task]}_text_img_agreed_lab_{split}.tsv'


def load_task(data_root, task):
    result = {}
    for split in SPLITS:
        rows = []
        seen = set()
        path = split_path(data_root, task, split)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for raw in csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE):
                original = raw['label']
                label = MERGED.get(original, original) if task == 'five' else original
                if raw['label_text'] != raw['label_image'] or label != raw['label_text']:
                    raise ValueError(f'Unagreed row in {path}: {raw["image_id"]}')
                image_id = raw['image_id']
                relative = PurePosixPath(raw['image'])
                if label not in LABELS[task] or image_id in seen:
                    raise ValueError(f'Invalid label or duplicate image ID in {path}: {image_id}')
                if relative.is_absolute() or relative.parts[0] != 'data_image' or '..' in relative.parts or relative.stem != image_id:
                    raise ValueError(f'Invalid image path in {path}: {relative}')
                seen.add(image_id)
                rows.append(dict(image_id=image_id, tweet_id=raw['tweet_id'], event=raw['event_name'],
                                 text=raw['tweet_text'], image=raw['image'], raw_label=original, label=label))
        result[split] = rows
    return result


def load_features(data_root):
    with np.load(Path(data_root) / 'features_resnet18.npz', allow_pickle=False) as cache:
        ids, values = cache['image_ids'].tolist(), cache['features']
        if (str(cache['weights']) != 'ResNet18_Weights.IMAGENET1K_V1' or
                values.shape != (len(ids), 512) or values.dtype != np.float32 or
                not np.isfinite(values).all() or len(set(ids)) != len(ids)):
            raise ValueError('Invalid ResNet-18 feature cache')
        return {key: i for i, key in enumerate(ids)}, values


def tokenize(text):
    """Preserve hashtag words (including camel case), mask URLs and account names."""
    text = unicodedata.normalize('NFKC', html.unescape(text)).replace('’', "'")
    text = LINK.sub(' <url> ', text)
    text = MENTION.sub(' <user> ', text)
    text = HASHTAG.sub(lambda m: ' ' + CAMEL_BOUNDARY.sub(' ', m[1]).replace('_', ' ') + ' ', text)
    return WORD.findall(text.casefold())


def cache_key(splits, max_length, min_freq, max_vocab):
    digest = hashlib.sha256()
    digest.update(f'{TOKENIZER_VERSION}:{max_length}:{min_freq}:{max_vocab}\n'.encode())
    # Dev/test enter this identity only to detect invalid cached encoded rows.
    for split in SPLITS:
        digest.update(f'{split}:{len(splits[split])}\n'.encode())
        for row in splits[split]:
            digest.update(json.dumps([row['image_id'], row['text']], ensure_ascii=False).encode())
            digest.update(b'\n')
    return digest.hexdigest()


def encode_text(splits, cache_dir=None, max_length=64, min_freq=2, max_vocab=20000):
    """Return (word→ID dict, {split: (int64 token IDs [N,L], lengths [N])}).

    Empty token sequences receive one UNK token for packed recurrent encoders.
    Use the actual training subset in splits['train'] when fitting a fraction.
    """
    if max_length < 1 or min_freq < 1 or max_vocab < 2:
        raise ValueError('max_length and min_freq must be positive; max_vocab must be at least 2.')
    cache = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f'tokens-{cache_key(splits, max_length, min_freq, max_vocab)}.npz'
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as contents:
                vocab = json.loads(str(contents['vocabulary']))
                return vocab, {s: (contents[f'{s}_ids'], contents[f'{s}_lengths']) for s in SPLITS}

    tokens = {s: [tokenize(r['text']) for r in splits[s]] for s in SPLITS}
    counts = Counter(token for row in tokens['train'] for token in row)
    ordered = sorted((token for token in counts if counts[token] >= min_freq),
                     key=lambda token: (-counts[token], token))
    vocab = {w: i for i, w in enumerate(['<pad>', '<unk>'] + ordered[:max_vocab - 2])}
    encoded = {}
    for split, sequences in tokens.items():
        ids = np.full((len(sequences), max_length), PAD, dtype=np.int64)
        lengths = np.empty(len(sequences), dtype=np.int64)
        for i, sequence in enumerate(sequences):
            values = [vocab.get(word, UNK) for word in sequence[:max_length]] or [UNK]
            ids[i, :len(values)] = values
            lengths[i] = len(values)
        encoded[split] = ids, lengths
    if cache is not None:
        with tempfile.NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as out:
            temp = Path(out.name)
        try:
            arrays = {f'{s}_{name}': arr for s in SPLITS for name, arr in zip(('ids','lengths'), encoded[s])}
            np.savez_compressed(temp, vocabulary=json.dumps(vocab, ensure_ascii=False), **arrays)
            os.replace(temp, cache)
        finally:
            temp.unlink(missing_ok=True)
    return vocab, encoded



