# Part C: what each research extension involves

Planning note written before any Part C experiment. The brief asks for **one** option; after the module leads asked for all of Part C (11 Dec), all three were run and are reported in notebook Sections 9 to 11.

Part C is optional (15 marks). Each option needs a hypothesis, a comparison with a baseline, and a controlled ablation. Credit depends on the quality of the experiment, so a change that fails to help can still earn full marks if the experiment and conclusions are sound. Final comparisons use seeds 0, 1, 2 (mean ± std), and the baseline, improved model and ablation should all get comparable budgets.

Everything below fits into the existing notebook:

- `run_experiment` and `evaluate_final` already log every run. For Part C runs, pass `stage="part_c"` in `start_run`. The environmental tables already have a `part_c` row and fill it in automatically.
- The cached ResNet18 features, the tokeniser/vocabulary code and `CrisisClassifier` can be reused as they are.
- Use a new `PART`/task key (e.g. `"C1"`) so experiment IDs and result files don't collide with Parts A and B.

## C1: missing modalities

**Question.** How badly does simple fusion degrade when the image or the text is missing at test time, and does a robustness mechanism help?

**What is required**
- Use Part A's official splits.
- Compare **simple fusion** (the Part A fusion model) with **either** gated fusion **or** modality dropout, plus one ablation.
- Test conditions: complete inputs; 25% and 50% missing images; 25% and 50% missing text.
- Use **identical fixed masks** for every model: generate them once with a fixed seed and save them.
- A missing modality is represented by **zeros**, and the model also gets **availability indicators** (two binary flags appended to the fused vector).
- Tune on the **validation** versions of these conditions and report macro-F1 for every condition.

**Implementation sketch**
- Masks: one boolean vector per split and condition, e.g. `torch.rand(N, generator=g) < 0.25`, saved to `results/C1_masks.pt`.
- Zeroing: multiply the text features (encoder output) and the image features by the mask, and concatenate `[text, image, has_text, has_image]`.
- *Modality dropout*: during training, randomly drop each modality with probability p (zeros + indicator = 0). p is the key hyperparameter (coarse {0.1, 0.3, 0.5}, then a fine pass).
- *Gated fusion*: learn a gate `g = sigmoid(W [t; i; flags])` and fuse `g * t' + (1 - g) * i'` after projecting both modalities to the same size.
- **Ablation ideas**: modality dropout *without* availability indicators; or the gate without indicators; or dropout on the image only.

**Risks / pitfalls**: masks must be identical across models and seeds; don't tune on test conditions; the model with indicators has slightly more parameters, so report parameter counts.

**Cost**: low. The extra conditions are evaluation-only (no retraining), so a new model is roughly one more Part A model family.

## C2: generalisation to a new disaster

**Question.** Do models trained on some disasters transfer to a disaster they have never seen, and does a domain-aware training change (e.g. event-balanced sampling) help?

**What is required**
- Regroup **Part A** data by `event_name`. Train on Harvey, Irma, Maria, Iraq–Iran and Sri Lanka (10,399 pairs), validate on California wildfires (1,195) and test on Mexico earthquake (1,114).
- **Check tweet/image overlap** between the new splits (the same tweet or image must not appear in two of them).
- Train **fresh** models with a **source-only vocabulary** (built from the five training events).
- Compare text-only, image-only, simple fusion and one change such as **event-balanced sampling** (`WeightedRandomSampler` with weights ∝ 1 / event size).
- **Mexico must stay out of model selection entirely.** Select on California.

**Implementation sketch**
- Concatenate train/dev/test of the informative agreed-label TSVs, then split by `event_name`. The counts above check the regrouping.
- Reuse `build_vocab` on the source rows only, and reuse `two_pass_search` with California as the validation set.
- **Ablation ideas**: label-balanced sampling instead of event-balanced (separates "balancing" from "event-awareness"); or event-balanced sampling for text-only vs. fusion.

**Risks / pitfalls**: there is a large domain shift (hurricanes/floods → earthquake), so absolute scores will drop. California is also a different event type, so validation is an imperfect proxy. Out-of-vocabulary rates on Mexico are worth reporting.

**Cost**: medium. It needs new searches for each modality on a new split (similar to Part A).

## C3: separate text and image labels

**Question.** Can one model predict whether the *text* and the *image* are informative separately, and is a joint four-class head or two binary heads better?

**What is required**
- Use the **official all-label** informativeness splits (13,608 / 2,237 / 2,237), in `crisismmd_datasplit_all/task_informative_text_img_*.tsv`, already downloaded in `data/raw/`.
- Map `label_text` and `label_image` to four states: **both informative, text only, image only, neither**.
- Compare:
  1. **independent predictions** (separate text-only and image-only models, each predicting its own label),
  2. a **four-class fusion head**,
  3. **two binary fusion heads** with **summed losses** (multi-task).
- Report **four-state macro-F1**, **each head's macro-F1** and **joint correctness** (both labels right).
- Note in the write-up that label disagreement does **not** establish factual contradiction between text and image.

**Implementation sketch**
- These TSVs contain non-agreed examples too, so build new tensors and a new training vocabulary. The image-feature cache must be extended to any new images. Extraction is logged as a `feature_extraction` run.
- Two heads: share the fused representation and add `head_text = nn.Linear(h, 2)` and `head_image = nn.Linear(h, 2)`, with `loss = ce(text) + ce(image)`. The four-state prediction is derived from the two heads.
- **Ablation ideas**: two heads without shared layers; or loss weighting between heads; or the two-head model fed the matching modality only.

**Risks / pitfalls**: the four states are imbalanced (the "image only" and "text only" states are rare), so per-state scores matter. There is also a larger dataset to cache.

**Cost**: medium to high. It needs new features for extra images and three model variants on a larger training set.

## Quick comparison

| | C1 Missing modalities | C2 New disaster | C3 Separate labels |
|---|---|---|---|
| New data preparation | masks only | regroup by event | new splits + new images |
| New training | 1–2 model variants | 4 models on a new split | 3 variants |
| Extra compute (relative) | low | medium | medium–high |
| Main risk | mask/indicator leakage, tuning on test conditions | Mexico leaking into selection, domain shift | rare states, label-semantics claims |
| Natural ablation | without indicators / without dropout | label-balanced vs event-balanced | shared vs separate heads |
