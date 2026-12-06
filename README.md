# COMP0220 Coursework: CrisisMMD multimodal classification (Parts A and B)

Everything is in one notebook, **`CrisisMMD_Coursework.ipynb`**. It covers the environmental-impact harness (Description 2), Part A (binary informativeness) and Part B (five-class humanitarian). Part C is not implemented here; `part_c_considerations.md` describes the three options.

## 1. Preparation

```bash
# from the coursework/ folder
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.12
pip install -r requirements.txt
```

The notebook downloads the data itself if it is missing (about 1.9 GB of images, plus the split TSVs):

- `data/raw/crisismmd_datasplit_agreed_label/` (official task-specific agreed-label splits [1, 2])
- `data/raw/CrisisMMD_v2.0/data_image/` (images; **not** included in the submission)

To fetch them by hand instead:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip && unzip crisismmd_datasplit_agreed_label.zip
curl -LO https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz && tar -xzf CrisisMMD_v2.0.tar.gz
```

The ResNet18 ImageNet weights (about 45 MB) are downloaded by torchvision the first time the notebook runs.

## 2. Running (CPU, full run)

```bash
jupyter nbconvert --to notebook --execute --inplace CrisisMMD_Coursework.ipynb --ExecutePreprocessor.timeout=-1
```

You can also open the notebook and choose *Run All*. Everything runs on the CPU; a GPU is used automatically if CUDA is available, but it isn't needed.

**Measured runtime (Apple M5, CPU only):** the first full execution took **≈ 97 min of compute** (112 min wall clock, including ~21 min with the laptop asleep). That breaks down as feature extraction ~6 min, hyperparameter searches ~81 min, and final runs plus evaluation ~11 min. A re-execution with all results cached takes **a few minutes**.

**Re-running is cheap.** Every training run saves `results/runs/<experiment_id>.json`, and if that file exists the run is reused instead of retrained. The image features are cached in `features/`. To reproduce from scratch, delete `features/`, `results/` and `checkpoints/`.

## 3. Results at a glance (test set, mean ± std over seeds 0, 1, 2)

| Part A (binary) | macro-F1 | accuracy | | Part B (five-class) | macro-F1 | accuracy |
|---|---|---|---|---|---|---|
| majority | 0.402 | 0.671 | | majority | 0.138 | 0.528 |
| image-only | 0.813 ± 0.003 | 0.835 | | image-only | 0.597 ± 0.001 | 0.778 |
| text TextCNN | 0.788 ± 0.015 | 0.818 | | text TextCNN | 0.553 ± 0.012 | 0.722 |
| text BiLSTM | 0.786 ± 0.005 | 0.816 | | fusion (CE) | 0.709 ± 0.009 | 0.819 |
| fusion TextCNN | 0.854 ± 0.000 | 0.870 | | fusion (class-weighted CE) | 0.724 ± 0.026 | 0.814 |
| fusion BiLSTM | 0.854 ± 0.001 | 0.872 | | | | |

Full tables, per-class scores and discussion are in the notebook and in `results/`. Environmental footprint of the whole study: **≈ 15 Wh [9–34] and ≈ 2.7 gCO₂e [1.1–7.1]** (Section 8).

## 4. Configuration and seeds

| Setting | Value |
|---|---|
| Image encoder | torchvision ResNet18, `IMAGENET1K_V1`, frozen, eval mode, `weights.transforms()`; 512-d pooled features cached once |
| Text | 128-d embeddings learned from scratch; training-only vocabulary (min. frequency 2, counted over unique tweets); 64-token limit |
| Text encoders | TextCNN (kernels 3/4/5, max-pool) or 1-layer BiLSTM (packed sequences, final fwd+bwd states) |
| Fusion | concatenation → Dropout → Linear → ReLU → Dropout → Linear |
| Optimiser | Adam, batch size 64, max 20 epochs, early stopping on validation macro-F1 (patience 3), best epoch restored |
| Tuning | coarse grid (seed 0, 12 configurations per model), then fine grid around the winner (seeds 0 and 1 averaged, 9 configurations) |
| Final runs | seeds 0, 1, 2; mean ± std reported; confusion matrices and error analysis use the median-validation-macro-F1 seed |
| Part B imbalance | class-weighted cross-entropy, w_c = N / (K n_c) from training labels; same architecture, hyperparameters and budget as the cross-entropy fusion model |

The selected hyperparameters are in `results/A_selected_configs.json` and `results/B_selected_configs.json`.

## 5. Outputs

| Path | Content |
|---|---|
| `results/experiment_log.csv` | **One row per run** (Description 2, Section 3): ID, part, task, run type, stage, model, seed, config, examples, epochs, hardware, runtime, CPU use, energy (low/central/high), carbon intensity, emissions, val/test macro-F1, status, cache use, rerun reason |
| `results/runs/<id>.json` | Config, per-epoch history (learning curves), selected epoch, val macro-F1, trainable parameters, training time; for final runs, also all val/test metrics and confusion matrices |
| `results/predictions/<id>_{dev,test}.csv` | Per-example predictions and class probabilities (tweet_id and image_id kept as strings) |
| `results/{A,B}_results_summary.csv`, `*_per_seed.csv`, `B_per_class.csv` | Result tables |
| `results/{A,B}_published_comparison.csv` | Accuracy compared with Ofli et al. (2020) |
| `results/{A,B}_error_analysis_examples.csv` | Examples used in the error analysis |
| `results/env_*.csv` | Environmental Tables 1 and 2 and the scaling scenarios |
| `results/excluded_examples.csv` | Rows excluded because their image could not be read |
| `checkpoints/<final id>.pt` | **Selected checkpoints** for every final model and seed (state dict, config, vocabulary, label names) |
| `figures/` | Label distribution, search plots, learning curves, confusion matrices, imbalance trade-off, environmental figures |

To load a checkpoint, run the notebook up to Section 4 (it builds `data` and the model classes), then:

```python
ckpt = torch.load("checkpoints/<id>.pt")
model = build_model(ckpt["config"], ckpt["config"]["task"])
model.load_state_dict(ckpt["model_state"])
```

## 6. Hardware and measurement

- Hardware: see the `hardware` column of the log (development machine: Apple M5, 10 logical cores, 24 GB RAM, CPU only).
- Energy: engineering estimate (Description 2, Section 5.2). Runtime and CPU utilisation are **measured** per run, while CPU/RAM power and PUE are **assumed**, each with a low/central/high value. The carbon intensity is the UK grid annual average (central 177 gCO₂e/kWh, range 124–207). All assumptions are in Section 1 of the notebook; change them there and Section 8 recomputes everything.
- Runtime is **awake** time (`time.monotonic()`, harness v1.1). Rows logged with v1.0 used wall-clock time: six Part B tuning runs that overlapped laptop sleep are flagged and reconstructed in Section 8, and the raw log is left unchanged. Part of Part B ran on battery in Low Power Mode (`power_source` column, from v1.1).
- Exclusions: dataset download, Python start-up, embodied carbon, monitors and other peripherals, and report writing.

## 7. References and reused code

1. Alam, Ofli, Imran (2018). *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters*. ICWSM. Dataset: https://crisisnlp.qcri.org/crisismmd
2. Ofli, Alam, Imran (2020). *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response*. ISCRAM. Author code (reference only, Python 2.7): https://github.com/firojalam/multimodal_social_media
3. torchvision ResNet18 weights and preprocessing: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html (BSD-3-Clause; weights from He et al. 2016)
4. Kim (2014). *Convolutional Neural Networks for Sentence Classification* (TextCNN design).
5. COMP0220 lab notebooks (device selection, `run_epoch`/`train_model` pattern, `make_loader`), adapted.
6. Energy convention for RAM power (0.375 W/GB): CodeCarbon methodology documentation.

The dataset is used under the CrisisMMD terms of use. The raw image archive is not redistributed.
