# Data protocol

Which files are used and how they are checked, how labels and splits are handled, and which rules keep the text, image and fusion models comparable. Adapted from Ian's `docs/DATA_PROTOCOL.md` (branch `Ian_work_1129`) to this notebook's pipeline. `python verify_data.py` checks the parts that can be checked automatically, and `tests/test_data_protocol.py` runs the same checks with the other unit tests.

## Sources and checks

| Resource | Source | Check |
|---|---|---|
| Agreed-label split files (six TSVs) | Official CrisisMMD release: `crisismmd_datasplit_agreed_label.zip` from [crisisnlp.qcri.org](https://crisisnlp.qcri.org/crisismmd.html) | SHA-256 and row count of each file (`verify_data.py`) |
| All-label informativeness split files (three TSVs, Part C3) | Official release: `crisismmd_datasplit_all.zip`, same page | SHA-256 and row count of each file (`verify_data.py`) |
| CrisisMMD v2.0 images | Official release: `CrisisMMD_v2.0.tar.gz` from the same page | Every image named in the nine files must exist (18,082 distinct images) |
| ResNet18 weights | `torchvision` `ResNet18_Weights.IMAGENET1K_V1` | Downloaded by torchvision, which verifies the file hash |

The notebook downloads the three archives if they are missing (Section 0). The three Part A files are byte-identical to the files Ian pinned from the author repository (same SHA-256). For Part B, Ian's files from the author repository still carry the eight original humanitarian labels. The official release used here has them already merged into five classes, and after Ian's mapping the label counts are identical (table below). Both pipelines therefore use the same examples and labels.

Raw files are never edited. Text normalisation happens only inside the tokeniser.

## Labels and official splits

Part A uses the `label` column as it is: `informative`, `not_informative`. Part B uses the five classes of Ofli et al. (2020, Section 3):

| Five-class label | Merged from | train | dev | test |
|---|---|---:|---:|---:|
| `affected_individuals` | affected individuals, injured or dead people, missing or found people | 71 | 9 | 9 |
| `infrastructure_and_utility_damage` | infrastructure and utility damage, vehicle damage | 612 | 80 | 81 |
| `rescue_volunteering_or_donation_effort` | unchanged | 912 | 149 | 126 |
| `other_relevant_information` | unchanged | 1,279 | 239 | 235 |
| `not_humanitarian` | unchanged | 3,252 | 521 | 504 |
| total | | 6,126 | 998 | 955 |

Part A has 9,601 / 1,573 / 1,534 pairs. The official train/dev/test membership is kept: the tasks are never pooled and re-split. Parts A and B are trained separately, and only the cached image features are shared.

`tweet_id` and `image_id` are always read as strings, so long IDs are never turned into floats. One tweet can come with several images. Each tweet–image pair is one example, as in the official files.

**Part C2 is the one exception to the official splits.** The brief asks for Part A to be regrouped by event: training on Harvey, Irma, Maria, Iraq–Iran and Sri Lanka (10,399 pairs), validation on the California wildfires (1,195) and testing on the Mexico earthquake (1,114). Section 10 checks the overlap between the new splits (tweet IDs, image files, identical images and identical text after removing retweet prefixes and links). Under a rule fixed before training, it removes the validation/test pairs whose image or text also appears in training: 2 from California and 2 from Mexico.

**Part C3 uses the official all-label informativeness splits** (13,608 / 2,237 / 2,237 pairs), unchanged. They contain every pair with its separate `label_text` and `label_image`; each agreed-label pair of Part A is in the same split there. The two labels give four states: `both` (text and image informative), `text_only`, `image_only`, `neither`. Training counts: 6,345 / 3,293 / 714 / 3,256. Part C1 uses Part A's splits with fixed, hash-based masks that remove the text or the image of 25% or 50% of the validation and test pairs (`results/C1_masks.csv`).

## Image checks and exclusions

Each image is opened with Pillow, converted to RGB and passed through the ResNet18 preprocessing. An image that fails is marked invalid. Every example that uses an invalid image is removed from **all** models of that task (text-only, image-only and fusion), so the modality comparisons use identical examples. The rule does not look at labels or predictions. The excluded examples are written to `results/excluded_examples.csv`; none were excluded in this dataset.

## Overlap between official splits

Section 2 of the notebook checks tweet-ID and image-ID overlap between the official train, dev and test files. There is none in either task. Identical image *content* under different IDs is checked in Part C2 (above), where it was found for 4 pairs, and in Part C3, where 42 training images reappear in the test split and 48 in validation (all reported, none removed, so the official splits stay as they are). The official splits are kept as they are, because the brief requires them.

## Vocabulary and image features

- **Vocabulary:** built separately for each task, from the **training** examples only. Each tweet is counted once, even if it has several images. A word enters the vocabulary if it appears in at least two training tweets (`MIN_FREQ = 2`; Ian's pipeline uses 1 with a 20,000-word cap). Index 0 is padding and index 1 is the unknown-word token. Tweets are cut or padded to 64 tokens; no tweet in these splits is longer.
- **Shared vocabulary:** all text and fusion models of a task, with either text encoder, use the same vocabulary. Part C2 builds its own vocabulary from the five training events only (6,135 tokens), and Part C3 one from the all-label training split (7,077 tokens), shared by all its models.
- **Class weights** (Part B) are computed from training labels only.
- **Image features:** `ResNet18_Weights.IMAGENET1K_V1`, its official preprocessing, encoder frozen in evaluation mode, final layer removed. This gives 512-d float32 features, computed once per image and cached in `features/` (the 5,374 images used only by Part C3 in a second file). Every model reads the same cached feature by image path.

## Using the data in experiments

Settings, checkpoints and early stopping are chosen on validation macro-F1 only. Test data is used for the final evaluation of the selected settings. Data loading, vocabulary building and feature extraction are logged in `results/experiment_log.csv` like every training run (Description 2).

## Known limitations

- **Garbled text:** many tweets contain wrongly decoded characters, for example `â€™` instead of `’`. They are kept in the raw data. The tokeniser drops most of the debris, and Section 8.1 compares three ways of handling it.
- **Duplicate images:** the content checks find exact copies only (identical cached features), not crops or recompressed versions.

## Licence and citation

CrisisMMD is released under CC BY-NC-SA 4.0. Cite Alam et al. (2018) for the dataset and Ofli et al. (2020) for the splits and the multimodal baseline. The raw images are not part of the submission.
