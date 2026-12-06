# CrisisMMD data and feature provenance

The six files in `agreed/` are the authors' original tweet–image TSV files, with their published row order and byte content. Each task has separate training, development and test partitions. Their source revision is `8862149a36f485f980cfd6ac719cba65e296647c`. The data are attributed to Firoj Alam, Ferda Ofli and Muhammad Imran. The publisher lists CC BY-NC-SA 4.0 for CrisisMMD. [Author files](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data) · [Publisher's agreed archive](https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip) · [Publisher's data card and licence](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708)

Part A uses the two informative-task labels directly. Part B follows the authors' published consolidation of injured/dead and missing/found people into affected individuals, and vehicles into infrastructure/utility damage. The projected joint target equals both released modality targets on every row. The original joint label is accessible as `raw_label` in the code. [Ofli et al. (2020)](https://arxiv.org/abs/2004.11838)

`agreed_image_sha256.json` maps all 12,708 agreed image paths to their source-byte SHA-256 digests from QCRI's pinned release. Before feature extraction, the local copy of all 18,082 released image files was checked against the QCRI digests. The source bytes had been obtained from the CrisisMMD v2.0 mirror. The repository contains derived feature vectors, split annotations and the checksums required to verify externally obtained photographs. [QCRI image files](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708/data_image) · [Archive mirror](https://www.kaggle.com/datasets/mohammadabdulbasit/crisismmd)

`features_resnet18.npz` contains 512 floating-point values per image, keyed by the string `image_ids`. Its metadata records torchvision 0.24.1+cu128, ResNet18, ImageNet-1K V1 and the transform. The original cache was produced on CUDA for the full image collection and then indexed by agreed image ID. The model uses pooled features before the final fully connected layer. `resnet18-f37072fd.pth` is the upstream checkpoint used to reproduce feature extraction and inference. [Torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Original model weights](https://download.pytorch.org/models/resnet18-f37072fd.pth)

## Verify or reproduce

Run these commands from the repository root using its Python environment.

```sh
python prepare_data.py --verify-package
python audit_data.py --output results/rechecked_data_audit.json
```

The first command verifies the nine delivered data files against `dataset_manifest.json`. The second reproduces split sizes, class support, event composition, vocabulary coverage, repeated photograph digests and cross-task ID overlap. To additionally compare three independently decoded CPU image vectors with the delivered CUDA-derived features, append `--images-root /path/to/CrisisMMD_v2.0`. The saved audit includes that comparison. Maximum absolute differences on the three examined vectors ranged from 0.00106 to 0.00138. The minimum cosine similarity was 0.99999988.

If a TSV is missing, `python prepare_data.py --download` restores it from the pinned author revision and checks its hash. To rebuild vectors from source, obtain CrisisMMD v2.0 separately and unpack it to a directory containing `data_image/`. Supply a new output path. Each photograph is checked against its publisher digest before decoding. [Original archive](https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz)

```sh
python extract_image_features.py --images-root /path/to/CrisisMMD_v2.0 --output rebuilt/features_resnet18.npz --device cpu
```

To train on the newly generated vectors, copy the `agreed/` directory into `rebuilt/` and supply `--data-root rebuilt` to the training entry point. CUDA reconstruction uses `--device cuda`. CPU and GPU convolution implementations can differ slightly. Alternatively, `python prepare_data.py --data-root rebuilt --from-cache /path/to/features_resnet18.npz` selects agreed image IDs from an existing compatible feature bank when `rebuilt/agreed/` contains the official TSVs.
