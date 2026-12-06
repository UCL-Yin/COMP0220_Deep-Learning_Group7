"""Measure the published splits, exact-image reuse, and train-fitted text coverage."""

import argparse
from collections import Counter
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from dataset import LABELS, SPLITS, encode_text, load_features, split_path, tokenize
from prepare_data import HERE, RELEASE, all_images, sha256, verified_splits


def raw_feature_check(images_root, data_root, images, index, values, hashes):
    import torch
    from extract_image_features import OfficialImages, frozen_resnet18
    torch.set_num_threads(1)
    model, weights = frozen_resnet18(data_root / 'resnet18-f37072fd.pth', 'cpu')
    records = [images[i] for i in (0, len(images) // 2, len(images) - 1)]
    inputs = OfficialImages(images_root, records, hashes, weights.transforms())
    with torch.inference_mode():
        observed = model(torch.stack([inputs[i] for i in range(len(inputs))])).numpy()
    expected = values[[index[key] for key, _ in records]]
    cosine = np.sum(observed * expected, axis=1) / (np.linalg.norm(observed, axis=1) * np.linalg.norm(expected, axis=1))
    return {'reference': 'packaged CUDA-derived vectors', 'replay_device': 'CPU', 'sample_rule': 'first, middle, last image ID',
            'image_ids': [key for key, _ in records], 'max_absolute_difference': np.max(np.abs(observed-expected), axis=1).tolist(),
            'cosine_similarity': cosine.tolist()}


def audit_task(splits, labels, hashes):
    vocab, encoded = encode_text(splits)
    stats, sets = {}, {}
    previous = set()
    for split, rows in splits.items():
        digest_list = [hashes[row['image']] for row in rows]
        if any(len(d) != 64 for d in digest_list):
            raise ValueError('Expected a SHA-256 digest for every image')
        ids, lengths = encoded[split]
        gold_counts = Counter(r['label'] for r in rows)
        stats[split] = {
            'pairs': len(rows), 'unique_tweets': len({r['tweet_id'] for r in rows}),
            'unique_image_ids': len({r['image_id'] for r in rows}),
            'unique_image_sha256': len(set(digest_list)), 'rows_with_image_from_earlier_split': sum(d in previous for d in digest_list),
            'class_counts': {label: gold_counts[label] for label in labels},
            'raw_label_counts': dict(sorted(Counter(r['raw_label'] for r in rows).items())),
            'events': dict(sorted(Counter(r['event'] for r in rows).items())),
            'truncated_text_pairs': sum(len(tokenize(r['text'])) > ids.shape[1] for r in rows),
            'unknown_token_fraction_among_retained_tokens': float(np.sum(ids == 1) / lengths.sum()),
        }
        sets[split] = {'tweet_id': {r['tweet_id'] for r in rows}, 'image_id': {r['image_id'] for r in rows},
                       'image_sha256': set(digest_list)}
        previous.update(digest_list)
    overlap = {f'{a}_{b}': {k: len(sets[a][k] & sets[b][k]) for k in sets[a]}
               for a, b in combinations(splits, 2)}
    return {'splits': stats, 'intersections': overlap, 'train_vocabulary_size': len(vocab)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=HERE / 'data')
    parser.add_argument('--output', type=Path, default=HERE / 'results' / 'data_audit.json')
    parser.add_argument('--manifest', type=Path, default=None, help='Optional destination for reproducible package checksums.')
    parser.add_argument('--images-root', type=Path, help='Optionally compare three cached vectors with decoded original photos on CPU.')
    parser.add_argument('--run-id', help='Unique optional raw image check ledger ID.')
    args = parser.parse_args()
    tasks = verified_splits(args.data_root)
    with (args.data_root / 'agreed_image_sha256.json').open(encoding='utf-8') as file:
        hashes = json.load(file)
    images = all_images(tasks)
    index, values = load_features(args.data_root)
    if set(index) != {i for i, _ in images} or set(hashes) != {p for _, p in images}:
        raise ValueError('Feature and hash coverage must match every agreed image')
    audit = {'source_tsvs': RELEASE, 'agreed_images': len(images), 'exact_distinct_images': len(set(hashes.values())),
             'features': list(values.shape), 'splits': list(SPLITS),
             'tasks': {t: audit_task(s, LABELS[t], hashes) for t, s in tasks.items()}}
    audit['cross_task_image_ids'] = {a: {b: len({r['image_id'] for r in rows} & {r['image_id'] for r in pairs})
                                        for b, pairs in tasks['five'].items()} for a, rows in tasks['binary'].items()}
    if args.images_root:
        from datetime import datetime, timezone
        from energy import Run
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        with Run(args.run_id or 'raw-feature-check-' + stamp, part='shared', task='both', model='resnet18', seed=42,
                 device='cpu', stage='development', run_type='debug', purpose='Characterise CPU-versus-CUDA embedding differences',
                 activity='features', cache='features_resnet18.npz') as run:
            result = raw_feature_check(args.images_root, args.data_root, images, index, values, hashes)
            run.update(examples_processed=len(result['image_ids']), **result)
            audit['raw_feature_spot_check'] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    if args.manifest:
        files = [split_path(args.data_root, t, s) for t in LABELS for s in SPLITS]
        files.extend(args.data_root / name for name in ('agreed_image_sha256.json', 'features_resnet18.npz', 'resnet18-f37072fd.pth'))
        manifest = {'sha256': {file.relative_to(args.data_root).as_posix(): sha256(file) for file in files},
                    'agreed_tables_revision': '8862149a36f485f980cfd6ac719cba65e296647c',
                    'image_hashes_revision': '10a5626ba112ab9c50369c473a2062bcf205d708',
                    'image_hashes_source': 'https://huggingface.co/datasets/QCRI/CrisisMMD',
                    'weights_url': 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
                    'data_license': 'CC BY-NC-SA 4.0', 'image_features': list(values.shape)}
        args.manifest.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'{len(images):,} agreed image IDs audited, results written to {args.output}')


if __name__ == '__main__':
    main()
