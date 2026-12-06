"""Rebuild agreed-pair ResNet18 features from raw image files obtained separately."""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

from energy import Run
from prepare_data import HERE, WEIGHTS_SHA, all_images, save_features, sha256, verified_splits


class OfficialImages(Dataset):
    def __init__(self, root, images, hashes, transform):
        self.root, self.images = root, images
        self.hashes, self.transform = hashes, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        _, relative = self.images[index]
        raw = (self.root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.hashes[relative]:
            raise ValueError(f'Original image differs from the publisher checksum: {relative}')
        with Image.open(BytesIO(raw)) as image:
            return self.transform(image.convert('RGB'))


def frozen_resnet18(weights_path, device):
    weights = ResNet18_Weights.IMAGENET1K_V1
    if weights_path is None:
        model = resnet18(weights=weights)
    else:
        if sha256(weights_path) != WEIGHTS_SHA:
            raise ValueError('Local weights differ from the ImageNet-1K V1 ResNet18 checkpoint')
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    model.fc = nn.Identity()
    return model.requires_grad_(False).to(device).eval(), weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images-root', type=Path, required=True, help='Directory containing data_image/.')
    parser.add_argument('--data-root', type=Path, default=HERE / 'data')
    parser.add_argument('--output', type=Path, required=True, help='New output NPZ. Existing files are preserved.')
    parser.add_argument('--weights-file', type=Path, help='Default uses packaged weights when available, otherwise torchvision.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--run-id', help='Unique energy ledger ID (default timestamp).')
    args = parser.parse_args()
    if args.output.exists() or args.batch_size <= 0 or args.threads <= 0 or args.workers < 0:
        parser.error('Use a new output path, positive batch/thread counts and nonnegative loader workers.')
    tasks = verified_splits(args.data_root)
    images = all_images(tasks)
    ids = [i for i, _ in images]
    train_ids = {r['image_id'] for s in tasks.values() for r in s['train']}
    hashes = json.loads((args.data_root / 'agreed_image_sha256.json').read_text(encoding='utf-8'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    with Run(args.run_id or 'agreed-resnet18-' + stamp, part='shared', task='both', model='resnet18',
             seed=42, n_train=len(train_ids), batch_size=args.batch_size, stage='development', activity='features',
             purpose='Verify raw image hashes and rebuild the frozen agreed-label feature bank',
             cache=args.output.name, device=args.device) as run:
        with run.fixed():
            torch.manual_seed(42)
            torch.set_num_threads(args.threads)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            weights_path = args.weights_file or args.data_root / 'resnet18-f37072fd.pth'
            model, weights = frozen_resnet18(weights_path if args.weights_file or weights_path.exists() else None,
                                             args.device)
            transform = weights.transforms()
            batches = DataLoader(OfficialImages(args.images_root, images, hashes, transform), shuffle=False,
                                 batch_size=args.batch_size, num_workers=args.workers, pin_memory=args.device=='cuda')
            features = np.empty((len(ids), 512), dtype=np.float32)
        offset = 0
        with torch.inference_mode():
            for batch_idx, pixels in enumerate(batches):
                values = model(pixels.to(args.device, non_blocking=args.device=='cuda')).cpu().numpy()
                features[offset:offset+len(values)] = values
                offset += len(values)
                if batch_idx % 20 == 0:
                    run.update(examples_processed=offset)
        if offset != len(ids):
            raise ValueError(f'Encoded {offset} images, expected {len(ids)}')
        save_features(args.output, ids, features, {'backbone': 'resnet18', 'weights': str(weights),
                      'preprocess': repr(transform), 'torchvision_version': torchvision.__version__})
        run.update(examples_processed=offset)
    print(f'Saved {len(ids):,} verified feature vectors to {args.output}')


if __name__ == '__main__':
    main()
