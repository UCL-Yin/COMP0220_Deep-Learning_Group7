# CrisisMMD Data Preparation and Unified Model Framework

This project provides shared data handling, frozen image features, text models, fusion models, and experiment records for Part A (binary classification) and Part B (five-class classification). The current stage covers data preparation, generation of the group image-feature cache, and small pilot runs. Final three-seed comparisons, test-set evaluation, error analysis, and the coursework report will be completed later.

The teaching team did not provide a feature cache, standard exclusion list, or pilot runtime estimates. This project generates these materials using fixed rules. For actual completion status, retained sample counts, validation results, and runtime, consult the generated audit and results files rather than treating expected counts in the source code as completed work.

## Entry point

In PowerShell, switch to the project directory and always use the project virtual environment. `run.py` loads the local `src` directory, so an editable installation is not required.

```powershell
Set-Location -LiteralPath 'H:\UCL\Year3Term1\Deep Learning\Coursework'
.\.venv\Scripts\python.exe run.py download --root . --workers 12
.\.venv\Scripts\python.exe run.py prepare --root .
.\.venv\Scripts\python.exe run.py features --root .
.\.venv\Scripts\python.exe run.py verify --root .
.\.venv\Scripts\python.exe run.py pilot --root .
.\.venv\Scripts\python.exe run.py summarize --root .
```

Run these commands in order: download and verify source files, validate images and create shared sample manifests, generate frozen ResNet18 features, then run framework checks and pilot experiments. Downloads are resumable; the feature command reuses a verified complete cache and resumes incomplete caches. Failed downloads must be resolved, not converted into exclusions by deleting samples.

If the image service rate-limits requests, the downloader waits according to `Retry-After` and resumes automatically. Re-running reuses files whose saved hashes match.

The environment uses Python 3.12, CPU PyTorch 2.15, and torchvision 0.29.2. An NVIDIA GPU is detected, but this project is currently installed and validated through the CPU path; CUDA has not been configured.

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Dependencies are declared in `pyproject.toml`; use the exported `requirements-lock.txt` for exact versions. The virtual environment is not a portable deliverable. On another machine, recreate it with a compatible Python version and install the locked dependencies.

With Python 3.12 installed, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

## Data sources and shared samples

The original agreed-label TSV files come from the paper authors’ [multimodal_social_media repository](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data), pinned to commit `8862149a36f485f980cfd6ac719cba65e296647c`. Images come from the official [QCRI/CrisisMMD dataset](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708), pinned to revision `10a5626ba112ab9c50369c473a2062bcf205d708`. The downloader fixes the SHA-256 hashes and expected row counts for all six TSV files, and records each image’s URL, byte count, and SHA-256 hash.

| Task | Official train rows | Official validation rows | Official test rows | Target |
|---|---:|---:|---:|---|
| A | 9,601 | 1,573 | 1,534 | informative / not_informative |
| B | 6,126 | 998 | 955 | five humanitarian categories |

The two tasks reference 12,708 unique images in total. All Part B images are included in Part A, so images are downloaded and cached once. These are official counts before image auditing; consult `reports/data_audit.json` for counts after auditing.

The original Part B files contain eight classes. Following [Section 3 of the original paper](https://arxiv.org/html/2004.11838), `injured_or_dead_people` and `missing_or_found_people` are merged into `affected_individuals`, while `vehicle_damage` is merged into `infrastructure_and_utility_damage`. No minority classes are removed to obtain the five-class task.

Within each task, text-only, image-only, and fusion models use the same processed manifest. If an image cannot be decoded strictly, that sample is excluded consistently from every model for that task, with the reason retained. Missing or failed downloads block preparation rather than becoming automatic exclusions. Official splits, sample order, and string-form tweet/image IDs are retained. See `docs/DATA_PROTOCOL.md` for the detailed protocol.

## Model and training conventions

| Component | Shared setting |
|---|---|
| Image encoder | ImageNet-pretrained ResNet18, `IMAGENET1K_V1`; all parameters frozen and in evaluation mode |
| Image input | Uses prescribed preprocessing; produces one 512-dimensional `float32` feature vector per image |
| Text representation | Trainable 128-dimensional embeddings; vocabulary built from each task training split only; maximum vocabulary size 20,000 and maximum length 64 tokens |
| TextCNN | Width 3/4/5 convolutions, padding-masked pooling, projected to a 128-dimensional text feature |
| BiLSTM | One-layer bidirectional LSTM, packed using real sequence lengths, producing a 128-dimensional text feature |
| Fusion | Concatenates the 128-dimensional text feature and 512-dimensional image feature, then applies a small MLP |
| Optimisation | Adam, initial learning rate 0.001, batch size 64, maximum 20 epochs |
| Model selection | Validation macro-F1, patience 3, retaining the earlier epoch for tied scores |

TextCNN and BiLSTM produce features of the same width, so the fusion classifier architecture remains fixed when the text encoder changes. Under the same seed, the classifier head also has the same initialisation. The image encoder is not trained during later model training. Parts A and B are initialised, vocabulary-built, and trained separately to avoid mixing checkpoints across tasks.

Configuration is centralised in `configs/default.json`. `text`, `image`, `fusion`, and `majority` share one training entry point. Part B can use `--loss weighted` for class weights computed only from training labels. Macro-F1 includes every class, including classes absent from a small pilot subset.

## Commands for later full experiments

The following are examples of final experiments, not part of the data-preparation workflow. Select configurations using validation data first, then run seeds 0, 1, and 2 as required by the coursework.

The eight-configuration experiment matrix is stored in `configs/experiments.json`. `scripts/run_compulsory.ps1` can sequentially run 24 final learned-model trainings and the Part A majority baseline. It produces validation results by default. Once all settings are confirmed, use `-EvaluateTest` during the first final run to explicitly request test evaluation.

```powershell
.\.venv\Scripts\python.exe run.py train --root . --task A --architecture fusion --text-encoder cnn --seed 0 --run-type final --epochs 20
.\.venv\Scripts\python.exe run.py train --root . --task A --architecture fusion --text-encoder bilstm --seed 0 --run-type final --epochs 20
.\.venv\Scripts\python.exe run.py train --root . --task B --architecture fusion --text-encoder cnn --loss weighted --seed 0 --run-type final --epochs 20
```

Normal training and pilot runs perform training, validation, and checkpoint selection only. Final test evaluation requires the explicit `--evaluate-test` flag during a final run. Debug and exploratory runs cannot request test evaluation. Frozen feature extraction for test images during preparation does not use labels or update the model, so it is not test-set model selection.

Once final training is complete, reuse the selected checkpoint without retraining:

```powershell
.\.venv\Scripts\python.exe run.py evaluate --root . --run-directory 'results/runs/REPLACE_WITH_FINAL_EXPERIMENT_ID'
```

Independent evaluation accepts only complete, successful final runs. Existing test results cannot be overwritten by default. An intentional repeat requires both `--rerun --reason-for-rerun 'reason'`; older results are retained and the added computation is tracked separately.

Each training run saves its configuration, actual sample selection, learning history, per-example validation probabilities, metrics, selected checkpoint, and environmental log. Pilot validation results are only for pipeline checking and runtime estimation; they must not be presented as final performance conclusions.

By default, the pilot runs each required learned configuration with seed 0, 512 training samples, 256 validation samples, and two epochs, then checks the Part A majority baseline. Models within a task use the same subsets. `reports/pilot_timings.csv` records actual runtime. Full-dataset timing is only extrapolated from sample counts and must not be treated as full-training measurement.

## Environmental impact tracking

Every data check, feature-extraction run, framework test, pilot, and later training run is registered through the run tracker. Completed, early-stopped, failed, and interrupted runs must be retained. Original data downloads and dependency installation are outside the model-development energy boundary, while group-generated image features are included.

The project uses an explicit engineering estimate rather than direct power-sensor measurement. Default assumptions in `configs/environment.json` are:

| Parameter | Current setting | Meaning |
|---|---:|---|
| CPU power and utilisation | 65 W × 0.5 | General assumption, not measured on this machine |
| RAM power | 5 W | General assumption |
| PUE | 1.0 | Current scenario assumption |
| Central total power | 37.5 W | Used to convert runtime into energy |
| Energy sensitivity range | 0.5–1.5× the central estimate | Scenario range, not a statistical confidence interval |
| Carbon intensity | 130.96 gCO₂e/kWh | UK annual electricity factor published by DESNZ in 2026, using 2025 data; not a real-time grid measurement |

`kgCO₂e = kWh × carbon intensity (gCO₂e/kWh) / 1000`. The execution location has been confirmed as the UK; see `docs/UK_CARBON_FACTOR.md` for the factor source and accounting boundary. The factor covers electricity generation only. The current boundary excludes transmission and distribution, upstream fuel supply, and equipment manufacture. Carbon-intensity lower and upper values remain 130.96; the energy range comes from power-assumption sensitivity, not an official confidence interval.

Early logs created before the execution location was confirmed use the original 200 g scenario value. `reports/emissions_recalculated.csv` provides a derived recalculation using the UK factor, linked by experiment ID. Changing the factor must not be described as energy saving. If GPU execution is enabled later, an appropriate GPU energy measurement or estimate must also be provided.

## Important files

| Path | Purpose |
|---|---|
| `data/raw/annotations/` | The six unchanged official TSV files |
| `data/raw/images/data_image/` | Official image directory structure |
| `data/raw/download_manifest.json` | Download completion status, source details, and file verification values |
| `data/raw/sources/` | Source READMEs, licence, and version information |
| `data/processed/A/`, `B/` | Train/dev/test manifests and training-only vocabularies |
| `data/processed/image_audit.json` | Strict decoding audit and hash for every image |
| `data/processed/exclusions.jsonl` | Shared exclusion records for all tasks; empty if nothing is excluded |
| `data/cache/resnet18/` | 512-dimensional features, image-ID index, cache metadata, and completion state |
| `reports/data_audit.json` | Original and retained counts, class distributions, and split-overlap checks |
| `reports/verification.json` | Framework verification result and environment versions |
| `reports/pilot_summary.json`, `pilot_timings.csv` | Pilot runs, measured runtime, and extrapolation assumptions |
| `reports/environment_summary.json` | Development energy summary and UK emissions estimates, retaining failed runs |
| `reports/preparation_status.json` | Overall status of data, cache, verification, and pilot experiments |
| `reports/figures/` | Matplotlib figures for class distribution and pilot runtime |
| `results/runs/` | Outputs for each training and validation run |
| `logs/environment/` | Registrations, per-run JSON records, and CSV/JSONL run summaries |

Do not submit `.venv`, original images, or downloaded caches. Keep the code, version information, configurations, data-processing protocol, experiment logs, selected models, and results required by the coursework. Retain source citations and licences whenever reusing data or models.
