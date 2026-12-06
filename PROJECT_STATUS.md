# COMP0220 Group 7: project status across all branches

*Snapshot: 6 December 2026. Prepared on branch `Ethan_work_1206` by reading every remote branch. No other branch was modified.*

## 1. Snapshot

| | |
|---|---|
| **Deadline** | 22 Dec 2026, 16:00 UK (as recorded from Moodle in Muxin's README; **please confirm on Moodle**) |
| **Weight** | Group coursework = 50% of the module (same source) |
| **Branches** | `main`, `Ian_work_1129`, `Edwin_work_1206`, `Muxin_work_1206` |

**Verdict.** Between them, the three branches cover almost the whole brief: Parts A and B, a Part C extension (C1), the environmental analysis, checkpoints and a video. **No single branch is submittable as-is**, though, and the branches cannot simply be merged. Each one is an **independent pipeline** with its own code, results layout, protocol and carbon factor, and they report different numbers for the same models. The most urgent task is a **group decision on one canonical pipeline**, followed by moving the missing pieces into it.

## 2. What the coursework asks for

Two briefs (both `.docx` files on `main`):

**Brief 1: CrisisMMD multimodal classification**

| Criterion | Marks |
|---|---:|
| Part A: binary informativeness, models and architecture comparison | 30 |
| Part B: five-class humanitarian, imbalance analysis | 25 |
| Part C: research extension (optional: C1 missing modalities, C2 new disaster, C3 separate labels) | 15 |
| Evaluation and error analysis | 15 |
| Reproducibility | 10 |
| Communication and contributions (8–10 min group video) | 5 |

Fixed setup: frozen ImageNet ResNet18 (512-d cached features), 128-d text embeddings with TextCNN or 1-layer BiLSTM, a training-only vocabulary, a 64-token limit, concat fusion with a small MLP, Adam, batch size 64, at most 20 epochs, and selection by validation macro-F1 with patience 3. Final runs use seeds 0/1/2 (mean ± std), and confusion-matrix runs are chosen by median validation macro-F1.

**Brief 2: environmental impact reporting.** Requirements:
- a per-run experiment log with the compulsory fields;
- kWh and kgCO₂e per run, plus totals by stage and by model;
- a wasted-compute ratio and performance-aware indicators;
- 10× and 100× scaling that separates fixed from data-dependent costs;
- matplotlib figures;
- a report section titled "Environmental Impact of Model Development" (500–800 words, subsections 7.1–7.6).

## 3. Branch map

```
main 1cac325 "Coursework Description"
 ├── Ian_work_1129   (3 commits, 29 Nov)  framework + data prep + Part A runs
 ├── Edwin_work_1206 (3 commits,  6 Dec)  notebook: Parts A + B + env report
 └── Muxin_work_1206 (1 commit,   6 Dec)  scripts: Parts A + B + C1 + report + video
```

- **Edwin's branch does not build on Ian's in git.** Both fork directly from `main` and share no commits or code. Edwin's work builds on Ian's *conceptually*, and the Edwin README credits `Ian_work_1129` for four things:
  - the tokeniser compared in the tokeniser ablation;
  - the fixed 128-d text-feature design;
  - the desktop power assumptions;
  - Ian's Part A results, which Edwin uses as an independent cross-check (notebook Section 8.5).
- **Muxin's branch is independent of both.** It is a separate implementation produced with an AI coding agent (see §4.3).
- `main` on GitHub still only holds the two brief documents.

## 4. Per-branch summary

### 4.1 `Ian_work_1129`: framework and data preparation (incomplete)

- **Stack:** an installable `src/crisismmd/` package (download, prepare, features, models, train, evaluate, tracking, summarize, verify), the `run.py` CLI, `pyproject.toml` + `requirements-lock.txt`, and **7 pytest files**. Windows/PowerShell, CPU.
- **Done:**
  - pinned downloads with SHA-256 checks;
  - a strict image audit and a shared exclusion list;
  - a ResNet18 feature cache;
  - framework verification and pilot runs with timings;
  - a run tracker for environmental logging;
  - `docs/DATA_PROTOCOL.md` and `docs/UK_CARBON_FACTOR.md`;
  - Part A validation/test runs (`results/part_a/`, `results/runs/<timestamp>/`).
- **Not done:** Part B, Part C, error analysis, the published-baseline comparison write-up, the environmental report section, and the video. The README describes final experiments as "to be completed later".
- **Environment:** engineering estimate with 65 W × 0.5 CPU + 5 W RAM and **DESNZ 130.96 gCO₂e/kWh**. About 5.1 Wh over 43 runs, per Edwin's report.
- **Strengths:** the cleanest software engineering (package, tests, data protocol, hash-pinned sources).
- **Weaknesses:** it stops at Part A, and the README run commands use an absolute Windows path.

### 4.2 `Edwin_work_1206`: complete Parts A and B in one notebook

- **Stack:** `CrisisMMD_Coursework.ipynb` (134 cells, runs end to end with no errors), plus helper scripts `notebook_code.py`, `tokeniser_ablation.py` and `measure_power.py` (macOS only). Apple M5, CPU only.
- **Done:**
  - Parts A and B in full, with every required model and metric;
  - two-stage grid-search tuning, then seeds 0/1/2;
  - six Part A and four Part B error-analysis examples;
  - the published-baseline comparison;
  - bootstrap CIs and paired tests;
  - modality reliance (one input zeroed);
  - per-event results;
  - the tokeniser ablation;
  - a cross-check against Ian's pipeline;
  - two extra seeds for Part B;
  - 31 final checkpoints (88 MB): 15 for Part A, 16 for Part B (including seeds 3 and 4 for Part B fusion);
  - per-example predictions;
  - a full environmental section with Tables 1 and 2, the wasted-compute ratio, 10×/100× scaling, figures and a device-sensitivity table.
- **Environment:** 572 logged runs, **28.4 Wh [16–65], 3.7 gCO₂e** at DESNZ 130.96 g. 50% of that is superseded v1 runs, which are reported openly.
- **Not done:**
  - Part C;
  - the video;
  - the environmental write-up is about 1,270 words (the limit is 500–800);
  - stale paths remain (`coursework/` folder, `../coursework_superseded_v1/`, `../.venv`).
- **Strengths:** the most rigorous protocol and statistical analysis, and the most transparent environmental log.
- **Weaknesses:**
  - everything lives in one notebook, and `notebook_code.py` executes cells by string marker, which is fragile;
  - training-time comparisons are confounded by battery and Low Power Mode runs;
  - the tuned learning rates are high (0.003–0.01), so validation curves are noisy and the best epoch is usually 2–3.

### 4.3 `Muxin_work_1206`: the most complete package, produced by an AI agent

- **Stack:** flat scripts (`prepare_data.py`, `extract_image_features.py`, `train.py`, `evaluate.py`, `models.py`, `impact.py`, `predict.py`, `verify_release.py`, `review_budget.py`, `cpu_pilot.py`). Trained on an **RTX 5080 GPU** (Windows).
- **Done:**
  - Parts A and B, plus **Part C1** (missing modalities: simple fusion vs gate vs gate + modality dropout, with fixed nested hash-based masks and availability flags);
  - **33 trained checkpoints** in `results/checkpoints/` (about 4 MB each);
  - predictions, analysis tables, paired intervals, an image-reuse sensitivity check and learning curves;
  - a **15-page ACM LaTeX report** (`report/report.pdf`);
  - an **8:55 narrated video** (`video/briefing.mp4`) with captions and a transcript;
  - an environmental ledger with 178 runs, including 7 failed runs.
- **Protocol differences from Edwin's branch:**
  - a single fixed config: lr 0.001, a 96-d branch projection and a 64-unit GELU head, with **no hyperparameter search**;
  - class weights ∝ **1/√n** (Edwin's are 1/n);
  - Part C selection uses the mean of the five validation conditions.
- **Environment:** **32 Wh central, 6.5 gCO₂e**, using **200 gCO₂e/kWh** (not the DESNZ factor the rest of the group uses). The `section.md` write-up is about 560 words, within the limit.
- **Risks to resolve before anything from this branch is submitted:**
  - The README and the video state that *"OpenAI Codex implemented the experiments, analysed the results and drafted this synthetic narration"*, and that *"individual contributions … await confirmation"*. This must be checked against the module AI-use policy. The video has to show **each member's real contribution**.
  - The branch commits the six TSVs, the feature cache (23 MB) and the ResNet18 weights (46 MB). It also **deletes the two brief `.docx` files** and stores `briefing.mp4` twice (repo root and `video/`).

## 5. Coverage against the brief

| Requirement | Ian | Edwin | Muxin |
|---|:---:|:---:|:---:|
| Data prep, official splits, string IDs, exclusions | ✅ | ✅ | ✅ |
| Part A: baseline, text, image, fusion, encoder swap | partial (runs only) | ✅ | ✅ |
| Part A: metrics, confusion matrix, params, training time | partial | ✅ | ✅ |
| Part A: six fusion help/fail examples | ❌ | ✅ | ✅ |
| Part B: text, image, fusion, CE vs imbalance intervention | ❌ | ✅ | ✅ |
| Part B: per-class scores, affected_individuals out of 9, four errors | ❌ | ✅ | ✅ |
| Hyperparameter tuning on validation | ❌ | ✅ (grid) | ❌ (fixed config) |
| Published-baseline comparison | ❌ | ✅ | ✅ |
| Part C extension | ❌ | ❌ | ✅ C1 |
| Statistical comparisons (bootstrap / paired) | ❌ | ✅ | ✅ |
| Per-run environmental log | ✅ | ✅ | ✅ |
| Env Tables 1 and 2, wasted compute, 10×/100× scaling | ❌ | ✅ | ✅ |
| Env report section (500–800 words) | ❌ | too long (~1,270) | ✅ (~560) |
| Selected checkpoints | ❌ (gitignored) | ✅ (31) | ✅ (33: 11 models × 3 seeds) |
| README with exact commands, hardware, seeds | partial | ✅ | ✅ |
| Automated tests | ✅ | ❌ | partial (`verify_release.py`) |
| 8–10 min group video | ❌ | ❌ | AI-narrated; contributions unconfirmed |
| AI-use statement / member contributions | ❌ | partial | flagged as unconfirmed |

## 6. Results comparison (test macro-F1, mean ± std over seeds 0/1/2)

| Model | Edwin | Muxin | Ian (via Edwin §8.5) |
|---|---|---|---|
| A majority | 0.402 | 0.402 | 0.402 |
| A text TextCNN | 0.788 ± 0.008 | 0.773 ± 0.007 | 0.767 ± 0.017 |
| A text BiLSTM | 0.788 ± 0.009 | – | – |
| A image | 0.813 ± 0.003 | 0.816 ± 0.007 | 0.810 ± 0.006 |
| A fusion TextCNN | 0.853 ± 0.012 | 0.859 ± 0.006 | 0.854 ± 0.010 |
| A fusion BiLSTM | 0.858 ± 0.004 | 0.855 ± 0.007 | 0.853 ± 0.005 |
| B text TextCNN | 0.521 ± 0.014 | 0.483 ± 0.043 | – |
| B image | 0.597 ± 0.001 | 0.645 ± 0.037 | – |
| B fusion, cross-entropy | **0.637 ± 0.007** | **0.709 ± 0.046** | – |
| B fusion, class-weighted | 0.712 ± 0.019 | 0.724 ± 0.014 | – |
| B affected_individuals correct /9 (CE; weighted) | 0,1,0; 3,6,4 | 4,1,2; 4,2,3 | – |

Muxin's C1 results:

| Test condition | Simple | Gate | Gate + dropout |
|---|---|---|---|
| Complete | 0.853 | 0.860 | 0.855 |
| Image missing 50% | 0.796 | 0.793 | 0.816 |
| Text missing 50% | 0.832 | 0.831 | 0.827 |

The paired interval for the primary C1 hypothesis includes zero.

**Interpretation.**
- **Part A is consistent:** all three pipelines agree within about 1 point on image and fusion. That means the Part A conclusions are robust whichever pipeline the group picks.
- **Part B is not consistent:**
  - Plain cross-entropy fusion differs by **7 points**, and image-only by 5.
  - In Edwin's pipeline, class weighting is a large, significant gain (+7.3, CI +2.0 to +11.8).
  - In Muxin's pipeline it is a small gain whose interval includes zero.
  - So the **headline imbalance conclusion depends on which pipeline is submitted.**
  - Likely causes are tuned high learning rates vs a fixed lr of 0.001, 1/n vs 1/√n class weights, different head architectures, and CPU vs GPU.

## 7. Conflicts between branches

### 7.1 Git conflicts (checked with `git merge-tree` on every pair)

| Pair | Conflicting files |
|---|---|
| Edwin + Ian | `README.md`, `.gitignore` (both add/add) |
| Edwin + Muxin | `README.md`, `.gitignore`, `requirements.txt` (torch 2.14.1 vs 2.9.1, different package sets) |
| Ian + Muxin | `README.md`, `.gitignore` |

Muxin's branch also deletes both brief `.docx` files. Ian's branch moves them to `docs/coursework_briefs/`. These textual conflicts are small and easy to resolve by hand.

### 7.2 Structural and semantic conflicts (the real problem)

- **Three incompatible pipelines.** Merging all three would leave three training codebases side by side: Ian's `src/` package, Edwin's notebook and Muxin's flat scripts.
- **Shared directories with different schemas:**
  - `results/runs/` holds timestamped directories (Ian), `<experiment_id>.json` (Edwin) and `fit-*/eval-*.json` (Muxin);
  - `results/predictions/` uses different filenames and columns in Edwin's and Muxin's branches.
- **Three environment logs:**
  - `logs/environment/` (Ian);
  - `results/experiment_log.csv` (Edwin);
  - `results/environment/experiment_log.csv` (Muxin).
- **Two carbon factors:** 130.96 g (Ian, Edwin) vs 200 g (Muxin). The group total has to use one factor.
- **Different results for the same models** (§6), especially in Part B.
- **Different data policies:**
  - Edwin's `.gitignore` ignores `data/` and `features/`;
  - Ian's ignores images, the cache and weights;
  - Muxin commits TSVs, features and weights.

## 8. What needs to be done (prioritised)

1. **Decide on one canonical pipeline (whole group, now).**
   - *Recommendation:* use Edwin's notebook as the base for Parts A and B, because it has the tuned protocol, the most thorough analysis and the DESNZ factor already shared with Ian.
   - Port Muxin's C1 design into it, or rerun C1 under the same protocol and hardware. The C1 design is gate vs gate + dropout, an ablation, fixed nested masks and availability flags.
   - Reuse Muxin's report structure, analyses (review budget, image-reuse check) and video storyboard only after reconciling the numbers.
   - Keep Ian's pipeline as the independent cross-check it already is.
2. **Reconcile the Part B discrepancy.** Explain or close the 7-point CE-fusion gap before claiming an imbalance conclusion. One controlled run would be enough: Edwin's model with lr 0.001, or with 1/√n weights.
3. **Part C (15 marks).** Make the C1 results come from the canonical pipeline, with seeds 0/1/2, baseline vs improved model vs ablation, and tuning on validation conditions only.
4. **Video (5 marks + communication).** 8–10 minutes, real voices or at least real member-attributed sections, and **each member's actual contribution**. Don't submit the AI-narrated video as-is.
5. **AI-use statement.** Check the module policy on Moodle or with the module leader, and declare AI use consistently across the code, report and video.
6. **One group environmental footprint.**
   - Use one carbon factor (DESNZ 130.96 g).
   - Combine the compute of all members: Edwin ≈ 28 Wh, Muxin ≈ 32 Wh (needs recomputing at 130.96 g), Ian ≈ 5.1 Wh. List hardware per member, since CPU and GPU estimates aren't comparable.
   - Trim the write-up to 500–800 words.
7. **Merge plan.** Create one integration branch into `main` with:
   - a single README, `.gitignore` and `requirements.txt`;
   - the brief `.docx` files restored, or moved to `docs/`;
   - no raw images;
   - a decision on whether the TSVs, the 23 MB feature cache and the 46 MB ResNet weights are committed;
   - one copy of any video file.
8. **Clean-up of Edwin's branch.** Fix the stale paths in the README and scripts, and update "Part C not implemented".
9. **Optional quality items:**
   - re-time the final configs under controlled conditions (no battery or Low Power Mode);
   - check whether lr = 0.01 sits on the edge of Edwin's grid;
   - replace the `notebook_code.py` cell-marker hack with a small module.

## 9. Open questions for the group

| Question | Owner | Answer |
|---|---|---|
| Which pipeline is canonical for submission? | all | |
| Who owns Part C (port or rerun C1)? | | |
| What explains the Part B CE-fusion gap (0.637 vs 0.709)? | | |
| What does the module AI-use policy allow, and how do we declare it? | | |
| Who records which part of the video? | | |
| Is Ian's and Muxin's compute added to the group footprint, and at which carbon factor? | | |
| Do we commit features/weights/TSVs, or document download steps only? | | |
| Tokeniser and vocabulary min-frequency (Edwin 2 vs Ian 1)? | | |
| Who performs the final merge into `main`, and by when? | | |
