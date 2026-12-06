# What does a photograph add to a disaster report?

COMP0220 · CrisisMMD v2.0 · 2026/27

This local repository contains the paired experiments for informativeness (A), humanitarian categories (B) and missing modalities (C1). Start with the [15-page ACM report](report/report.pdf), the [narrated technical briefing](video/briefing.mp4) or its [timestamped transcript](video/transcript.md). The [editable manuscript](report/report.tex) and [English captions](video/captions.srt) accompany the rendered files.

## Results

| Validation-selected model | Held-out mean macro-F1 ± sample SD | Interpretation |
| --- | ---: | --- |
| A · TextCNN fusion | 0.859 ± 0.006 | Image-only reached 0.816. Changing the fusion text encoder to a BiLSTM gave 0.855. |
| B · class-weighted fusion | 0.724 ± 0.014 | Ordinary fusion reached 0.709. The weighted runs identified 4, 2 and 3 of the 9 affected-individual cases. |
| C1 · gate plus modality dropout | 0.855 ± 0.009 (complete) | At 50% missing images, 0.816 versus 0.793 for the ordinary gate. At 50% missing text, 0.827 versus 0.831. |

See the [Part A, Part B and C1 test summaries](results/analysis/) for the mean and sample standard deviation of seeds 0, 1 and 2, and the [selection record](results/selection.json) for validation-selected families and representative seeds. The report gives six Part A cases, four Part B errors, class-specific outcomes on the nine affected-individual examples, and a comparison to the published accuracies. Each row in a prediction file contains the original tweet and image IDs, reference class, probabilities and availability flags.

## Run on a CPU

Use Python 3.12 from the repository root. The study ran on Windows with Python 3.12.15. On Windows, a new environment can be created and activated as follows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python prepare_data.py --verify-package
python verify_release.py
python predict.py --part A --sample-id 905064623199719425_0
python predict.py --part C --text "Floodwater has reached the houses"
```

The last three commands work offline after installation. The verification checks all prediction inventories and checkpoint hashes, then independently recomputes selected probabilities on the CPU, including Part C missing-input cases. A new photograph can be scored with `python predict.py --part B --text "The bridge has collapsed" --image path/to/photo.jpg`. The package includes the matching ResNet18 weights. The nine-file data manifest covers the six official TSVs, the frozen features, the image-byte hashes and the pretrained weights. See [data sources, licences and reconstruction](data/README.md).

## Repeat every fit and generate predictions

A full CPU run uses four threads, the cached 512-dimensional image features, and a fresh output directory.

```sh
python train.py --device cpu --threads 4 --data-root data --out repeat/results --cache repeat/tokens
```

The recorded full training used a GeForce RTX 5080, CUDA 12.8, an AMD Ryzen 9 9950X3D and 61.6 GiB of installed RAM visible to Windows. With the CUDA 12.8 PyTorch wheel installed, the equivalent command is:

```sh
python train.py --device cuda --threads 4 --data-root data --out repeat/results --cache repeat/tokens
```

Choose a different `--out` directory when changing software, device or protocol. On interruption, rerunning the same command can reuse completed, checksum-verified fits. Seeds, optimiser settings, the data fingerprints, vocabularies and missingness construction are recorded in [configs](results/configs/). The limit is 20 epochs with patience 3, batch size 64, 128-dimensional text embeddings, 64 tokens and Adam at 0.001. Part B ordinary and weighted cross-entropy have identical architectures and budgets. Part C selects by the equally weighted mean of five validation-condition macro-F1 scores. Frozen image features are shared, while every task fits its own supervised weights.

The full-run command trains 33 networks, records the deterministic majority baseline, locks validation choices and then evaluates all configurations on the official test sets. It also saves every checkpoint, learning history, individual prediction and run log. The author TSVs supply 9,601 / 1,573 / 1,534 pairs for A and 6,126 / 998 / 955 for B. The third task uses Part A's partitions.

A separate four-thread CPU pilot ran one complete Part A fusion epoch in 1.65 seconds and its validation pass in 0.06 seconds. Input preparation, model setup, training and validation took 5.87 seconds together. Peak process resident memory was 0.676 GiB. This measures the cached-feature workload on this workstation. The system and other applications use additional memory. Reproduce it with `python cpu_pilot.py --data-root data --out repeat/results --threads 4`. [Pilot record](results/cpu_pilot.json)

## Rebuild the analysis and manuscript

After a fresh full run, recompute the independent metrics and the fixed review-budget diagnostic.

```sh
python evaluate.py --data data/agreed --results repeat/results --figures repeat/report/figures --run-id repeat-metric-audit
python review_budget.py --results repeat/results --run-id repeat-review-budget
```

The evaluation rereads the official labels, verifies predictions and selection, and recreates the comparison tables, confusion matrices, learning curves and paired tweet-bootstrap intervals. The report and tables describe the recorded run. A new run on different hardware may produce slightly different probabilities or selected epochs. To rebuild the delivered manuscript from its packaged evidence on Windows with Tectonic installed, run:

```powershell
pwsh -File .\report\build.ps1
```

The script verifies and unpacks the included TeX resources into a fresh directory, builds offline, and writes `report/report.pdf`. Use `-TectonicPath` for an engine outside PATH. The package retains upstream ACM and TeX notices in [report/vendor](report/vendor/).

Rebuild the delivered environmental summaries from their frozen ledgers with `python impact.py --rebuild`. The [historical runs](results/historical_runs/) include one shared visual extraction and development on an earlier population. Those electricity estimates enter the project footprint. The performance tables use the official agreed-label experiments.

## Rebuild the 8:55 briefing

The video includes spoken English audio and a switchable subtitle track. The transcript lists chapter start times. On a separate working copy with FFmpeg on PATH and an English Windows desktop speech voice installed, edit the storyboard and run:

```powershell
python video/render.py text
python video/render.py speech --run-id repeat-video-speech
python video/render.py video --run-id repeat-video-cut
```

The renderer also accepts `--ffmpeg PATH`. Each take regenerates `video/briefing.mp4`, the captions and the transcript. Choose fresh run IDs for another take. The technical narration identifies the project's use of AI and the group roles that still require member confirmation.

## Evidence and attribution

| Question | Files |
| --- | --- |
| Which source rows and class merges were used? | [Audit](results/data_audit.json), [source and checksum manifest](data/dataset_manifest.json) |
| What did each seed select? | [Fit records](results/fits/), [selection](results/selection.json), [model checkpoints](results/checkpoints/) |
| How do I check a false positive? | [Predictions](results/predictions/), [confusion matrices and curves](report/figures/), [analysis tables](results/analysis/) |
| Which items lost a modality? | [Dev and test masks](results/masks/), [gate implementation](models.py) |
| How was electricity estimated? | [Operational ledger, comparisons and scaling scenarios](results/environment/), [current runs](results/runs/), [historical records](results/historical_runs/) |
| How was the video prepared? | [Editable storyboard](video/storyboard.json), [rendering script](video/render.py), [speech engine entry](video/narrate.ps1) |

The requester supplied the official brief. OpenAI Codex wrote and executed the implementation, assembled the analysis and drafted the report and synthetic English narration. Individual group-member work has not been confirmed. The Moodle coursework and submission pages inspected on 28 November 2026 did not specify an assignment-specific GenAI category. UCL directs students to ask the module leader when acceptable use is unclear. The local materials make the role of AI explicit. [Coursework page](https://moodle.ucl.ac.uk/course/section.php?id=1381186) · [Official brief](https://moodle.ucl.ac.uk/mod/resource/view.php?id=9459712) · [Environmental guidance](https://moodle.ucl.ac.uk/mod/resource/view.php?id=9459716) · [UCL assessment guidance](https://www.ucl.ac.uk/study/current-students/exams-and-assessments/assessment-success-guide/engaging-generative-ai-your-education-and-assessment)

UCL lists group activity as 50% of the module. The group coursework submission page lists 22 December 2026 at 16:00 UK time. [Module catalogue](https://www.ucl.ac.uk/module-catalogue/modules/deep-learning-for-robotics-and-artificial-intelligence-COMP0220) · [Moodle assessment](https://moodle.ucl.ac.uk/mod/assign/view.php?id=8523348)

