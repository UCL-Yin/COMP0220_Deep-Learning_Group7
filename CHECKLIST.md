# Coursework checklist (status 12 Dec 2026, after the module leads' answers)

Legend: [x] done · [ ] not done

## Setup (brief: dataset and model setup)
- [x] CrisisMMD v2.0 official agreed-label TSVs; official splits kept; tweet_id/image_id as strings
- [x] Consistent exclusions for invalid images (0 excluded, identical across models)
- [x] Frozen ImageNet ResNet18 (eval mode, prescribed preprocessing), 512-d features cached
- [x] 128-d embeddings, TextCNN and one-layer BiLSTM, training-only vocabulary, 64-token limit
- [x] Adam, batch 64, max 20 epochs, early stopping on validation macro-F1 (patience 3)
- [x] Fusion classifier identical across text encoders (fixed 128-d text features, 640-d input, same initial weights)
- [x] All text/fusion models retrained with the fixed width; superseded files moved out of the submission (kept locally)

## Part A — binary (30 marks)
- [x] Majority-class baseline
- [x] Text-only (TextCNN, BiLSTM), image-only, fusion, TextCNN→BiLSTM swap; tuned on validation; seeds 0/1/2
- [x] Wider two-pass search (72 configurations, or 48 sampled of 216 for TextCNN models, then 9 × 2 seeds), incl. classifier depth; results moved ≤ 1 point in Part A
- [x] Macro-F1, accuracy, informative precision/recall, confusion matrix, trainable params, training time
- [x] Six examples where fusion helps or fails, with discussion (rewritten for the new runs)
- [x] Comparison with Ofli et al. (accuracy), discussion of differences

## Part B — five-class (25 marks)
- [x] Majority-class baseline
- [x] Text-only, image-only, fusion; cross-entropy vs class-weighted CE (weights from training labels, same budget)
- [x] Macro-F1, weighted-F1, accuracy, per-class scores, confusion matrices, affected_individuals correct (of 9)
- [x] Four errors analysed; common vs rare class trade-off (rewritten for the new runs)
- [x] Published comparison

## Part C — extension (15 marks)
- [x] Group decision (7 Dec): submit C2 only. C1 was run, then removed from the submission ; its 6.7 Wh stays in the footprint as its own stage. Module leads (11 Dec): mention C1 briefly, so a snapshot, results and figure are in `part_c1_not_submitted/` and the report has a short Appendix A
- [x] C2 unseen disaster (Section 9): brief's event split, overlap checks + removal rule, source-only vocabulary, own search, event- vs label-balanced sampling, seen-vs-unseen reference; hypothesis not supported, discussion written
- [ ] Muxin's attribution: to agree with him (8 Dec)

## Evaluation rules / error analysis (15 marks)
- [x] Seeds 0, 1, 2 with mean ± std
- [x] Per-example predictions and probabilities retained
- [x] Confusion-matrix runs chosen by median validation macro-F1 before looking at test
- [x] Bootstrap intervals and paired comparisons (Section 8.2)
- [x] Modality reliance: one input zeroed at test time (Section 8.3)
- [x] Results by disaster event (Section 8.4)
- [x] Part B extra seeds 3 and 4 (Section 8.6)
- [x] Part B checks (Section 8.7): ReLU after the TextCNN projection and the selected lr are not the cause of the weaker plain-loss / text results
- [x] Part B discussion notes the text cost of the fixed 128-d projection (now < 2 points on validation, none on test)

## Tokeniser
- [x] Side-by-side comparison of current vs Ian's tokeniser
- [x] Three-way validation ablation (current / Ian / hybrid) — Section 8.1; Part A within 0.8 points, Part B current clearly best (settings tuned with it)
- [x] Decision (group, 7 Dec): keep the current tokeniser
- [x] Decision (group, 7 Dec): keep min. frequency 2

## Environmental impact (Description 2)
- [x] Harness logs every run (incl. helper scripts and additional analyses)
- [x] Carbon intensity: UK DESNZ 2026 factor, 130.96 gCO2e/kWh; recomputed for all rows
- [x] DEVICE_PROFILE switch (laptop / desktop) + sensitivity table
- [x] Superseded and additional-analysis runs reported as their own stages
- [x] Tables 1 and 2, wasted-compute ratio, 10×/100× scaling, figures (Section 10, incl. Part C)
- [x] Section 10.8 written report updated to the final log (1,613 rows, 69 Wh, 9.1 gCO2e; group total with Ian's pipeline 75 Wh, 9.8 gCO2e), C2 only
- [x] Section 10.8 is 796 words (excluding tables), within the brief's 500–800
- [ ] Optional: measured CPU power with `measure_power.py` (needs your password)
- [x] Ian's logged compute (5.1 Wh) added to the group total as its own line (Section 10.2)

## Reproducibility (10 marks)
- [x] Notebook runs end to end without errors; cached re-execution ~1 min
- [x] Pinned requirements.txt
- [x] Selected checkpoints for every final model and seed
- [x] README updated (results, configuration, carbon factor, device profile, outputs, references)
- [x] Cross-check with Ian's independent pipeline (Section 8.5)
- [x] Data protocol and carbon-factor notes adapted from Ian's (`docs/`)
- [x] `verify_data.py`: pinned SHA-256 and row counts of the six split files (Part A files identical to Ian's), label counts, all 12,708 images
- [x] 27 unit tests adapted from Ian's (`python -m unittest discover -s tests`), no data or training needed
- [x] Paths in README and scripts refer to the repository root
- [x] Decision (group, 7 Dec): submit this notebook; Ian's docs and tests adapted into it

## Report (Moodle: 15 pages, ACM single column, refs and appendices excluded)
- [x] Draft in `report/` (`main.pdf`, ~11 pages of body text): Parts A, B, C2, further analyses, environmental section (7.1–7.6), limitations, reproducibility, GenAI statement; Appendix A: C1 (run, not submitted)
- [ ] Group: fill in surnames, each member's GenAI entry and the contributions appendix; read and edit the text

## Submission and communication (5 marks)
- [ ] 8–10 minute group video (design, comparisons, imbalance, extension, limitations, each member's contribution)
- [x] Citations: DESNZ 2026 factor and Ian's pipeline credited in README
- [ ] Check Moodle for deadline and AI-use policy statement requirements

## Git
- [x] Branch Edwin_work_1206: pre-change results + code-change commit
- [x] Regenerated results, analyses and write-up pushed
- [x] Wider search, Part C1 + C2, updated text pushed (7 Dec)
- [ ] Merge `Edwin_work_1206` into `main` through a pull request
