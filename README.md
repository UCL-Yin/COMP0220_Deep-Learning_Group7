# COMP0220 Coursework: CrisisMMD multimodal classification (Parts A, B and C)

**Group 7:** Ethan Hocquellet, Eric (Muxin) Li, Edwin Redhead, Ian (Qichen) Yin  
**Repository:** https://github.com/UCL-Yin/COMP0220_Deep-Learning_Group7  
**Video:** https://youtu.be/vIREcBeNo8o

**The main code body is the notebook, `CrisisMMD_Coursework.ipynb`.** It holds the whole pipeline: data download and loading, preprocessing, the frozen image features, the models, training and evaluation, the environmental-impact harness (Description 2), Part A (binary informativeness), Part B (five-class humanitarian), the additional analyses (Section 8), Part C and the environmental report (Section 12). Running it from top to bottom reproduces every result, table and figure. For Part C, C2 (generalisation to an unseen disaster, Section 10) is our submitted extension; C1 (missing modalities, Section 9) and C3 (separate text and image labels, Section 11) were also run and are kept because their runs are part of the logged compute.

| Path | What it is |
|---|---|
| `CrisisMMD_Coursework.ipynb` | Main code body: the full pipeline, every experiment, results, figures and discussion |
| `notebook_code.py` | Loads the notebook's definition cells, so the scripts and tests below reuse its code instead of copying it |
| `tokeniser_ablation.py`, `projection_ablation.py`, `learning_rate_check.py` | Helper scripts for the checks in notebook Sections 8.1 and 8.7 |
| `measure_power.py` | Optional check of the CPU power assumption |
| `verify_data.py`, `tests/` | Data check and unit tests of the notebook's code |
| `docs/` | Data protocol and carbon-factor notes |
| `results/`, `checkpoints/`, `figures/` | Outputs (see Section 5) |

## 1. Preparation

```bash
# from the repository root
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.12
pip install -r requirements.txt
```

The notebook downloads the data itself if it is missing (about 1.9 GB of images, plus the split TSVs):

- `data/raw/crisismmd_datasplit_agreed_label/` (official task-specific agreed-label splits [1, 2]; Parts A, B, C1, C2)
- `data/raw/crisismmd_datasplit_all/` (official all-label splits with separate text and image labels; Part C3)
- `data/raw/CrisisMMD_v2.0/data_image/` (images; **not** included in the submission)

To fetch them by hand instead:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip && unzip crisismmd_datasplit_agreed_label.zip
curl -LO https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_all.zip && unzip crisismmd_datasplit_all.zip
curl -LO https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz && tar -xzf CrisisMMD_v2.0.tar.gz
```

The ResNet18 ImageNet weights (about 45 MB) are downloaded by torchvision the first time the notebook runs.

## 2. Running (CPU, full run)

```bash
jupyter nbconvert --to notebook --execute --inplace CrisisMMD_Coursework.ipynb --ExecutePreprocessor.timeout=-1
```

You can also open the notebook and choose *Run All*. Everything runs on the CPU; a GPU is used automatically if CUDA is available, but it isn't needed.

**Measured runtime (Apple M5, CPU only):** a full execution from scratch takes ≈ 8 hours of compute: feature extraction ~10 min, Part A/B hyperparameter searches ~3.2 h (part of it measured in macOS Low Power Mode, which is slower), Part A/B final runs plus evaluation ~30 min, Part C1 ~45 min, Part C2 ~75 min, Part C3 ~1.8 h, additional analyses and helper scripts ~30 min. A re-execution with all results cached takes a few minutes.

Four helper scripts reuse the notebook's code (through `notebook_code.py`) and log their runs in the same experiment log:

```bash
python tokeniser_ablation.py   # Section 8.1: three tokenisers, text-only TextCNN, seeds 0-2 (~8 min); run after the notebook
python projection_ablation.py  # Section 8.7: Part B TextCNN models without the ReLU after the projection (~4 min)
python learning_rate_check.py  # Section 8.7: Part B fusion models with lr = 0.001 (~3 min)
python measure_power.py        # optional: measure CPU power with macOS powermetrics (asks for an admin password)
```

**Checks (no training, a few seconds):**

```bash
python verify_data.py                     # SHA-256 and row counts of the nine split files, label counts, all 18,082 images present
python -m unittest discover -s tests -v   # 33 unit tests of the notebook's code (skips the data tests if the data is missing)
```

The unit tests load only the notebook's functions and classes (`notebook_code.load_definitions_only`), so they load no data, train nothing and never write to the experiment log. They cover the tokeniser and vocabulary, model shapes, the identical fusion classifier for both text encoders, padding, gradients, early stopping, metrics, class and sampling weights, the energy log, the Part C2 event split, the Part C3 states and two-head loss and, if the data is present, the data protocol (including the C3 state counts). They are adapted from the tests in Ian's pipeline (branch `Ian_work_1129`). Their tests of package-specific machinery (checkpoint guards, resumable feature caches) have no counterpart in the notebook and were not ported.

`docs/DATA_PROTOCOL.md` describes the data sources, checks, label mapping, splits and exclusion rules. `docs/UK_CARBON_FACTOR.md` documents the carbon factor.

Re-running is cheap: every training run saves `results/runs/<experiment_id>.json`, and if that file exists the run is reused, not retrained. The image features are cached in `features/`. To reproduce from scratch, delete `features/`, `results/` and `checkpoints/`.

## 3. Results at a glance (test set, mean ± std over seeds 0, 1, 2)

| Part A (binary) | macro-F1 | accuracy | | Part B (five-class) | macro-F1 | accuracy |
|---|---|---|---|---|---|---|
| majority | 0.402 | 0.671 | | majority | 0.138 | 0.528 |
| image-only | 0.813 ± 0.003 | 0.835 | | image-only | 0.593 ± 0.015 | 0.768 |
| text TextCNN | 0.798 ± 0.004 | 0.822 | | text TextCNN | 0.552 ± 0.020 | 0.710 |
| text BiLSTM | 0.793 ± 0.008 | 0.817 | | fusion (CE) | 0.652 ± 0.003 | 0.803 |
| fusion TextCNN | 0.851 ± 0.013 | 0.867 | | fusion (class-weighted CE) | 0.710 ± 0.009 | 0.817 |
| fusion BiLSTM | 0.857 ± 0.009 | 0.874 | | | | |

Full tables, per-class scores and discussion are in the notebook and in `results/`. Bootstrap intervals (Section 8.2): fusion beats image-only in both parts and class weighting beats plain cross-entropy in Part B; TextCNN and BiLSTM are not reliably different. Environmental footprint of the whole study: **≈ 87 Wh [49–200] and ≈ 11.4 gCO₂e [6.4–26.1]** (Section 12): Part A/B hyperparameter searches 34%, Part C3 19%, Part C2 13%, Part C1 8%, and 16% from a first version that was retrained after a design fix (see Section 4 of the notebook). With Ian's cross-check pipeline (5.1 Wh) the group total is ≈ 92 Wh and 12.0 gCO₂e.

**Part C (test, mean ± std over seeds 0, 1, 2).** Each hypothesis was stated before training, and none is supported.

| C1: missing modalities (Part A splits), macro-F1 | complete | mean of 4 incomplete conditions |
|---|---|---|
| simple fusion (baseline) | 0.855 ± 0.010 | 0.827 ± 0.008 |
| simple fusion + modality dropout (hypothesis) | 0.856 ± 0.008 | 0.829 ± 0.008 |
| gated fusion | 0.860 ± 0.005 | 0.816 ± 0.016 |
| gated fusion + modality dropout | 0.859 ± 0.007 | 0.833 ± 0.007 |

Modality dropout: +0.2 points with a missing input for simple fusion (interval −0.5 to +1.0), but +1.7 (+0.9 to +2.5) for gated fusion, which without it is the least robust arm.

| C2: unseen disaster (train 5 events, validate California, test Mexico) | macro-F1 |
|---|---|
| majority | 0.419 |
| image-only | 0.768 ± 0.009 |
| text-only TextCNN | 0.659 ± 0.004 |
| fusion | 0.759 ± 0.025 |
| fusion, event-balanced sampling (hypothesis) | 0.763 ± 0.010 |
| fusion, label-balanced sampling (ablation) | 0.773 ± 0.010 |

Neither sampler is a reliable improvement (+0.4 and +1.4 points, intervals include zero, both worse on validation). On the unseen earthquake, image features transfer and learned text features do not: image-only ≥ fusion, both ~10 points above text-only.

| C3: separate text and image labels (all-label splits) | four-state macro-F1 | joint correctness |
|---|---|---|
| majority (`both`) | 0.158 | 0.460 |
| independent text-only TextCNN + image-only | 0.562 ± 0.010 | 0.653 ± 0.007 |
| independent fusion models (one per label) | 0.551 ± 0.008 | 0.660 ± 0.007 |
| fusion, four-class head (baseline) | 0.547 ± 0.014 | 0.656 ± 0.007 |
| fusion, four-class head, class-weighted (ablation) | 0.548 ± 0.005 | 0.633 ± 0.013 |
| fusion, two binary heads (hypothesis) | 0.535 ± 0.006 | 0.662 ± 0.004 |

Two heads are −1.2 points on four-state macro-F1 (interval −2.7 to +0.3); class weighting reliably lowers joint correctness (−2.2, −3.4 to −1.1). Networks that see both inputs pull text-only and image-only pairs towards `both`, so the independent single-input models score highest on four-state macro-F1 (not reliably).

## 4. Configuration and seeds

| Setting | Value |
|---|---|
| Image encoder | torchvision ResNet18, `IMAGENET1K_V1`, frozen, eval mode, `weights.transforms()`; 512-d pooled features cached once |
| Text | 128-d embeddings learned from scratch; training-only vocabulary (min. frequency 2, counted over unique tweets); 64-token limit |
| Text encoders | TextCNN (kernels 3/4/5, max-pool, linear projection to 128-d) or 1-layer BiLSTM (64 units per direction, packed sequences, final fwd+bwd states = 128-d) |
| Fusion | concatenation of 128-d text and 512-d image features (640-d) → Dropout → Linear → ReLU → Dropout (one or two hidden layers, tuned) → Linear. The classifier is identical for both text encoders and is created first, so with the same seed both fusion models start from the same classifier weights |
| Optimiser | Adam, batch size 64, max 20 epochs, early stopping on validation macro-F1 (patience 3), best epoch restored |
| Tuning | wide pass (seed 0): lr {3e-4, 1e-3, 3e-3, 1e-2} × dropout {0, 0.2, 0.5} × classifier width {128, 256, 512} × hidden layers {1, 2} = 72 configurations, plus TextCNN filters {50, 100, 200} for TextCNN-based models (random sample of 48 of the 216). Fine pass around the winner (lr × 0.5/1/2, dropout ± 0.1; seeds 0 and 1 averaged, 9 configurations). Fusion BiLSTM reuses the tuned fusion TextCNN settings (controlled swap) |
| Final runs | seeds 0, 1, 2; mean ± std reported; confusion matrices and error analysis use the median-validation-macro-F1 seed |
| Part B imbalance | class-weighted cross-entropy, w_c = N / (K n_c) from training labels; same architecture, hyperparameters and budget as the cross-entropy fusion model |
| Part C1 | Part A fusion (TextCNN) with missing inputs as zero vectors plus two availability indicators; 2 × 2 design (concatenation / gate × with / without modality dropout); fixed hash-based masks (25% within 50%, same pairs for image and text); tuning and early stopping on the mean validation macro-F1 over five conditions; equal budget per arm (9 configurations × 2 seeds) |
| Part C2 | event split from the brief (10,399 / 1,195 / 1,114 pairs; 2 + 2 duplicate-image pairs removed from validation and test); vocabulary from training events only; same two-pass search on California; event- and label-balanced sampling with `WeightedRandomSampler` (one epoch = as many draws as training pairs) |
| Part C3 | official all-label splits (13,608 / 2,237 / 2,237 pairs), four states from the text and image labels; vocabulary from C3 training tweets (7,077 words); features of the 5,374 extra images cached in a second file; every model gets the fine pass only (lr × 0.5/1/2, dropout ± 0.1, seeds 0 and 1, 18 runs) around the Part A setting of its type; two-head model = same network and initial weights as the four-class head, loss = sum of the two binary cross-entropies (`TwoHeadClassifier`) |

The selected hyperparameters are in `results/{A,B,C1,C2,C3}_selected_configs.json`.

## 5. Outputs

| Path | Content |
|---|---|
| `results/experiment_log.csv` | One row per run (Description 2, Section 3): ID, part, task, run type, stage, model, seed, config, examples, epochs, hardware, runtime, CPU use, energy (low/central/high), carbon intensity, emissions, val/test macro-F1, status, cache use, rerun reason |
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
| `results/C1_*.csv`, `figures/C1_missing_modalities.png` | Part C1: masks, search, per-seed and summary results, bootstrap comparisons, affected-pairs scores |
| `results/C2_*.csv`, `figures/C2_search_*.png` | Part C2: overlap checks, training mix per sampler, results, bootstrap comparisons, seen vs unseen |
| `results/C3_*.csv`, `figures/C3_*.png` | Part C3: state counts, overlap checks, disagreement examples, search, per-seed and summary results, per-state F1, bootstrap comparisons, confusion matrices, learning curves |
| `results/excluded_examples.csv` | Rows excluded because their image could not be read |
| `checkpoints/<final id>.pt` | Selected checkpoints for every final model and seed of Parts A, B, C1, C2 and C3 (state dict, config, vocabulary, label names). Checkpoints of the Section 8.6 extra seeds, the Section 8.7 checks and the earlier, smaller search are not included; their results and predictions are. |
| `docs/` | Data protocol and carbon-factor notes |
| `tests/`, `verify_data.py` | Unit tests and the data check (see Section 2) |
| `figures/` | Label distribution, search plots, learning curves, confusion matrices, imbalance trade-off, environmental figures |

To load a checkpoint, run the notebook up to Section 4 (it builds `data` and the model classes), then:

```python
ckpt = torch.load("checkpoints/<id>.pt")
model = build_model(ckpt["config"], ckpt["config"]["task"])
model.load_state_dict(ckpt["model_state"])
```

Part C1 checkpoints are `MissingModalityClassifier` models (Section 9 builds them from the saved config). Part C2 and C3 checkpoints load with `build_model` like Parts A and B, after running the data cell of Section 10 or 11 (it builds that part's vocabulary; C3 also adds the extra image features).

## 6. Hardware and measurement

- Hardware: see the `hardware` column of the log (development machine: Apple M5, 10 logical cores, 24 GB unified memory, shown as 26 GB in the log because it is printed in decimal units; CPU only).
- Energy: engineering estimate (Description 2, Section 5.2). Runtime and CPU utilisation are **measured** per run, while CPU/RAM power and PUE are **assumed**, each with a low/central/high value. `DEVICE_PROFILE` in Section 1 selects the power assumptions (`laptop`: Apple M5, used for every logged run; `desktop`: 65 W CPU / 5 W RAM, ±50%). Carbon intensity: 130.96 gCO₂e/kWh, UK DESNZ 2026 conversion factor for electricity generation (2025 data), annual average, used for low/central/high. Section 12 recomputes every row's emissions from its energy, so older rows logged with another factor are corrected in the tables (the raw log is not edited).
- Runtime is **awake** time (`time.monotonic()`, harness v1.1+). Rows logged with v1.0 used wall-clock time: six Part B tuning runs that overlapped laptop sleep are flagged and reconstructed in Section 12, and the raw log is left unchanged. Some runs ran on battery and some with macOS Low Power Mode on (`power_source` column).
- Superseded runs: the first version of the text and fusion models (variable text width) stays in the log and is reported as its own stage; the current runs have `_d128` in their IDs. Part A/B final runs of configurations that the wider search replaced are also counted as superseded, so Table 1's final training and Table 2 cover only the selected models.
- Exclusions: dataset download, Python start-up, embodied carbon, monitors and other peripherals, report writing, and the group member's independent pipeline used only for the cross-check (logged in their own branch).

## 7. References and reused code

1. Alam, Ofli, Imran (2018). *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters*. ICWSM. Dataset: https://crisisnlp.qcri.org/crisismmd
2. Ofli, Alam, Imran (2020). *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response*. ISCRAM. Author code (reference only, Python 2.7): https://github.com/firojalam/multimodal_social_media
3. torchvision ResNet18 weights and preprocessing: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html (BSD-3-Clause; weights from He et al. 2016)
4. Kim (2014). *Convolutional Neural Networks for Sentence Classification*. EMNLP, pp. 1746–1751 (TextCNN design).
5. COMP0220 lab notebooks (device selection, `run_epoch`/`train_model` pattern, `make_loader`), adapted.
6. Energy convention for RAM power (0.375 W/GB): CodeCarbon methodology documentation.
7. UK Department for Energy Security and Net Zero (2026). *Greenhouse gas reporting: conversion factors 2026* (electricity generation, 2025 data, 0.13096 kgCO₂e/kWh): https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026
8. Ian's independent pipeline (branch `Ian_work_1129`): Part A results used for the cross-check in Section 8.5, the tokeniser compared in Section 8.1, the fixed 128-d text-feature design, the desktop power assumptions, the choice of the DESNZ carbon factor, the pinned split-file hashes, and the data protocol, carbon-factor note and unit tests adapted in `docs/` and `tests/`.
9. Muxin's independent pipeline (branch `Muxin_work_1206`): the Part C1 design (simple fusion vs gated fusion vs gated fusion with modality dropout, fixed hash-based nested masks, availability indicators, selection on the mean of the five validation conditions), re-implemented in Section 9 with our settings and protocol; their class-weighted Part B result is quoted in Section 8.7. No code was copied.

The dataset is used under the CrisisMMD terms of use. The raw image archive is not redistributed.
