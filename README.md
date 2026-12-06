# COMP0220 Coursework: CrisisMMD multimodal classification (Parts A and B)

Everything is in one notebook, **`CrisisMMD_Coursework.ipynb`**. It covers the environmental-impact harness (Description 2), Part A (binary informativeness), Part B (five-class humanitarian), additional analyses (Section 8) and the environmental report (Section 9). Part C is not implemented here; `part_c_considerations.md` describes the three options.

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

**Measured runtime (Apple M5, CPU only):** a full execution from scratch takes **≈ 90–100 min of compute**: feature extraction ~6 min, hyperparameter searches ~70–80 min, final runs plus evaluation ~11 min, additional analyses ~10 min. A re-execution with all results cached takes **a few minutes**.

Four helper scripts reuse the notebook's code (through `notebook_code.py`) and log their runs in the same experiment log:

```bash
python tokeniser_ablation.py   # Section 8.1: three tokenisers, text-only TextCNN, seeds 0-2 (~8 min); run after the notebook
python projection_ablation.py  # Section 8.7: Part B TextCNN models without the ReLU after the projection (~4 min)
python learning_rate_check.py  # Section 8.7: Part B fusion models with lr = 0.001 (~3 min)
python measure_power.py        # optional: measure CPU power with macOS powermetrics (asks for an admin password)
```

**Re-running is cheap.** Every training run saves `results/runs/<experiment_id>.json`, and if that file exists the run is reused instead of retrained. The image features are cached in `features/`. To reproduce from scratch, delete `features/`, `results/` and `checkpoints/`.

## 3. Results at a glance (test set, mean ± std over seeds 0, 1, 2)

| Part A (binary) | macro-F1 | accuracy | | Part B (five-class) | macro-F1 | accuracy |
|---|---|---|---|---|---|---|
| majority | 0.402 | 0.671 | | majority | 0.138 | 0.528 |
| image-only | 0.813 ± 0.003 | 0.835 | | image-only | 0.597 ± 0.001 | 0.778 |
| text TextCNN | 0.788 ± 0.008 | 0.820 | | text TextCNN | 0.521 ± 0.014 | 0.718 |
| text BiLSTM | 0.788 ± 0.009 | 0.819 | | fusion (CE) | 0.637 ± 0.007 | 0.808 |
| fusion TextCNN | 0.853 ± 0.012 | 0.867 | | fusion (class-weighted CE) | 0.712 ± 0.019 | 0.797 |
| fusion BiLSTM | 0.858 ± 0.004 | 0.876 | | | | |

Full tables, per-class scores and discussion are in the notebook and in `results/`. Bootstrap intervals (Section 8.2): fusion beats image-only in both parts and class weighting beats plain cross-entropy in Part B; TextCNN and BiLSTM are not reliably different. Environmental footprint of the whole study: **≈ 29 Wh [17–67] and ≈ 3.8 gCO₂e [2.2–8.8]** (Section 9), half of it from a first version that was retrained after a design fix (see Section 4 of the notebook).

## 4. Configuration and seeds

| Setting | Value |
|---|---|
| Image encoder | torchvision ResNet18, `IMAGENET1K_V1`, frozen, eval mode, `weights.transforms()`; 512-d pooled features cached once |
| Text | 128-d embeddings learned from scratch; training-only vocabulary (min. frequency 2, counted over unique tweets); 64-token limit |
| Text encoders | TextCNN (kernels 3/4/5, max-pool, linear projection to 128-d) or 1-layer BiLSTM (64 units per direction, packed sequences, final fwd+bwd states = 128-d) |
| Fusion | concatenation of 128-d text and 512-d image features (640-d) → Dropout → Linear → ReLU → Dropout → Linear. The classifier is identical for both text encoders and is created first, so with the same seed both fusion models start from the same classifier weights |
| Optimiser | Adam, batch size 64, max 20 epochs, early stopping on validation macro-F1 (patience 3), best epoch restored |
| Tuning | coarse grid (seed 0, 12 configurations per model), then fine grid around the winner (seeds 0 and 1 averaged, 9 configurations). TextCNN: filter count; BiLSTM (fixed width): classifier hidden size; fusion BiLSTM reuses the tuned fusion TextCNN settings (controlled swap) |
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
| `results/env_*.csv` | Environmental Tables 1 and 2, the scaling scenarios and the device-profile sensitivity |
| `results/tokeniser_ablation_*.csv` | Tokeniser ablation (Section 8.1) |
| `results/projection_ablation_*.csv`, `results/learning_rate_check_*.csv` | Part B checks: projection without ReLU, lr = 0.001 (Section 8.7) |
| `results/bootstrap_*.csv` | Bootstrap intervals and paired comparisons (Section 8.2) |
| `results/modality_reliance.csv`, `results/{A,B}_per_event.csv` | Fusion with one input zeroed (8.3); results by disaster event (8.4) |
| `results/A_cross_check_ian.csv`, `results/B_extra_seeds.csv` | Cross-check with an independent implementation (8.5); Part B seeds 3 and 4 (8.6) |
| `results/excluded_examples.csv` | Rows excluded because their image could not be read |
| `checkpoints/<final id>.pt` | **Selected checkpoints** for every final model and seed (state dict, config, vocabulary, label names). The Section 8.7 check runs are not included (47 MB); their results and predictions are. |
| `figures/` | Label distribution, search plots, learning curves, confusion matrices, imbalance trade-off, environmental figures |

To load a checkpoint, run the notebook up to Section 4 (it builds `data` and the model classes), then:

```python
ckpt = torch.load("checkpoints/<id>.pt")
model = build_model(ckpt["config"], ckpt["config"]["task"])
model.load_state_dict(ckpt["model_state"])
```

## 6. Hardware and measurement

- Hardware: see the `hardware` column of the log (development machine: Apple M5, 10 logical cores, 24 GB RAM, CPU only).
- Energy: engineering estimate (Description 2, Section 5.2). Runtime and CPU utilisation are **measured** per run, while CPU/RAM power and PUE are **assumed**, each with a low/central/high value. `DEVICE_PROFILE` in Section 1 selects the power assumptions (`laptop`: Apple M5, used for every logged run; `desktop`: 65 W CPU / 5 W RAM, ±50%). Carbon intensity: **130.96 gCO₂e/kWh**, UK DESNZ 2026 conversion factor for electricity generation (2025 data), annual average, used for low/central/high. Section 9 recomputes every row's emissions from its energy, so older rows logged with another factor are corrected in the tables (the raw log is not edited).
- Runtime is **awake** time (`time.monotonic()`, harness v1.1+). Rows logged with v1.0 used wall-clock time: six Part B tuning runs that overlapped laptop sleep are flagged and reconstructed in Section 9, and the raw log is left unchanged. Some runs ran on battery and some with macOS Low Power Mode on (`power_source` column).
- Superseded runs: the first version of the text and fusion models (variable text width) stays in the log and is reported as its own stage; the current runs have `_d128` in their IDs.
- Exclusions: dataset download, Python start-up, embodied carbon, monitors and other peripherals, report writing, and the group member's independent pipeline used only for the cross-check (logged in his own branch).

## 7. References and reused code

1. Alam, Ofli, Imran (2018). *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters*. ICWSM. Dataset: https://crisisnlp.qcri.org/crisismmd
2. Ofli, Alam, Imran (2020). *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response*. ISCRAM. Author code (reference only, Python 2.7): https://github.com/firojalam/multimodal_social_media
3. torchvision ResNet18 weights and preprocessing: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html (BSD-3-Clause; weights from He et al. 2016)
4. Kim (2014). *Convolutional Neural Networks for Sentence Classification* (TextCNN design).
5. COMP0220 lab notebooks (device selection, `run_epoch`/`train_model` pattern, `make_loader`), adapted.
6. Energy convention for RAM power (0.375 W/GB): CodeCarbon methodology documentation.
7. UK Department for Energy Security and Net Zero (2026). *Greenhouse gas reporting: conversion factors 2026* (electricity generation, 2025 data, 0.13096 kgCO₂e/kWh): https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026
8. Group member's independent pipeline (branch `Ian_work_1129`): Part A results used for the cross-check in Section 8.5, the tokeniser compared in Section 8.1, the fixed 128-d text-feature design and the desktop power assumptions.

The dataset is used under the CrisisMMD terms of use. The raw image archive is not redistributed.
