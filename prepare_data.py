"""Verify the packaged data, fetch missing official splits, or reuse a frozen feature bank."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from dataset import LABELS, SPLITS, load_features, load_task, split_path
from energy import Run


HERE = Path(__file__).resolve().parent
RELEASE = 'https://raw.githubusercontent.com/firojalam/multimodal_social_media/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data/'
WEIGHTS_SHA = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
SPLIT_SHA = {
    'binary': {'train': 'e87dae90a02ec96143e52d035346fc0bf0b960dc3560885983fd01b4a961891d',
               'dev': '34f70342ec8d71c9ac39385c05e891cc7fa46f245105bb20263720450987cf77',
               'test': '5937b90fc5459fbbb63ea3da7877768d14248d00f5d7b2f9d648cbebe5b21faf'},
    'five': {'train': 'd4a1f6acc4a70355a23932c1b5a3ea16d26875a2f22bb12da9888045efd06b61',
             'dev': '419808df9078bf62d0ca0ef8118e7b983c4366c6afe8ce7bd16556a79f7e29a8',
             'test': '9261417c712da9de927ea33e4a361c5647b33ef091dc87284ec905b62fadbfc5'},
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_splits(data_root, download=False):
    for task in LABELS:
        for split in SPLITS:
            path = split_path(data_root, task, split)
            expected = SPLIT_SHA[task][split]
            if download and not path.exists():
                with urlopen(RELEASE + path.name, timeout=90) as response:
                    payload = response.read()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError(f'Downloaded release file has a different checksum: {path.name}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            if sha256(path) != expected:
                raise ValueError(f'Official TSV checksum mismatch: {path}')
    return {task: load_task(data_root, task) for task in LABELS}


def all_images(tasks):
    records = {}
    for splits in tasks.values():
        for rows in splits.values():
            for row in rows:
                if records.setdefault(row['image_id'], row['image']) != row['image']:
                    raise ValueError(f'Multiple image paths for {row["image_id"]}')
    return sorted(records.items())


def save_features(path, ids, values, metadata):
    if values.dtype != np.float32 or values.shape != (len(ids), 512) or not np.isfinite(values).all():
        raise ValueError('Expected one finite float32 512-vector per image')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as out:
        tmp = Path(out.name)
    try:
        np.savez_compressed(tmp, image_ids=ids, features=values, **metadata)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=HERE / 'data')
    parser.add_argument('--download', action='store_true', help='Fetch missing agreed TSVs at the pinned author revision.')
    parser.add_argument('--verify-package', action='store_true', help='Also check exact bytes against the delivered package manifest.')
    parser.add_argument('--from-cache', type=Path, help='An existing ResNet-18 ImageNet-1K V1 NPZ to subset by image ID.')
    parser.add_argument('--run-id', help='Optional unique log ID when subsetting --from-cache.')
    args = parser.parse_args()
    tasks = verified_splits(args.data_root, download=args.download)
    ids = [key for key, _ in all_images(tasks)]
    feature_path = args.data_root / 'features_resnet18.npz'
    if args.from_cache:
        if args.from_cache.resolve() == feature_path.resolve():
            parser.error('Choose a source cache distinct from the output.')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        with Run(args.run_id or 'agreed-cache-' + stamp, part='shared', task='both', model='resnet18',
                 device='cpu', seed=0, stage='development', purpose='Subset an existing verified ImageNet feature bank',
                 activity='features', cache=feature_path.name) as run:
            with np.load(args.from_cache, allow_pickle=False) as src:
                positions = {key: i for i, key in enumerate(src['image_ids'].tolist())}
                if (len(positions) != len(src['image_ids']) or str(src['backbone']) != 'resnet18'
                        or str(src['weights']) != 'ResNet18_Weights.IMAGENET1K_V1'):
                    raise ValueError('Source cache ID uniqueness or encoder mismatch')
                values = src['features'][[positions[key] for key in ids]]
                meta = {key: src[key] for key in ('backbone', 'weights', 'preprocess', 'torchvision_version')}
                save_features(feature_path, ids, values, meta)
            run.update(examples_processed=len(ids), n_train=len({r['image_id'] for s in tasks.values() for r in s['train']}))
    index, values = load_features(args.data_root)
    if sorted(index) != ids:
        raise ValueError('Feature IDs differ from the union of both agreed tasks')
    weights = args.data_root / 'resnet18-f37072fd.pth'
    if weights.exists() and sha256(weights) != WEIGHTS_SHA:
        raise ValueError('Local ImageNet weights have a different checksum')
    if args.verify_package:
        manifest = json.loads((args.data_root / 'dataset_manifest.json').read_text(encoding='utf-8'))
        for relative, expected in manifest['sha256'].items():
            if sha256(args.data_root / relative) != expected:
                raise ValueError(f'Package checksum mismatch: {relative}')
    print(json.dumps({'official_tsvs': 6, 'sha256_verified': True, 'features': list(values.shape),
                      'weights_verified': weights.exists(),
                      'task_pairs': {t: {s: len(r) for s, r in ss.items()} for t, ss in tasks.items()}}, indent=2))


if __name__ == '__main__':
    main()
