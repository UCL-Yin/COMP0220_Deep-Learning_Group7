# Coursework checklist (status 6 Dec 2026, ~22:00)

Legend: [x] done · [ ] not done

## Setup (brief: dataset and model setup)
- [x] CrisisMMD v2.0 official agreed-label TSVs; official splits kept; tweet_id/image_id as strings
- [x] Consistent exclusions for invalid images (0 excluded, identical across models)
- [x] Frozen ImageNet ResNet18 (eval mode, prescribed preprocessing), 512-d features cached
- [x] 128-d embeddings, TextCNN and one-layer BiLSTM, training-only vocabulary, 64-token limit
- [x] Adam, batch 64, max 20 epochs, early stopping on validation macro-F1 (patience 3)
- [x] Fusion classifier identical across text encoders (fixed 128-d text features, 640-d input, same initial weights)
- [x] All text/fusion models retrained with the fixed width; superseded files moved to `../coursework_superseded_v1/`

## Part A — binary (30 marks)
- [x] Majority-class baseline
- [x] Text-only (TextCNN, BiLSTM), image-only, fusion, TextCNN→BiLSTM swap; tuned on validation; seeds 0/1/2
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
- [ ] Not started. C1 (missing modalities) planned in part_c_considerations.md; Section 8.3 motivates it

## Evaluation rules / error analysis (15 marks)
- [x] Seeds 0, 1, 2 with mean ± std
- [x] Per-example predictions and probabilities retained
- [x] Confusion-matrix runs chosen by median validation macro-F1 before looking at test
- [x] Bootstrap intervals and paired comparisons (Section 8.2)
- [x] Modality reliance: one input zeroed at test time (Section 8.3)
- [x] Results by disaster event (Section 8.4)
- [x] Part B extra seeds 3 and 4 (Section 8.6)
- [x] Part B checks (Section 8.7): ReLU after the TextCNN projection and the selected lr are not the cause of the weaker plain-loss / text results
- [x] Part B discussion notes the ~3-point text cost of the fixed 128-d projection

## Tokeniser
- [x] Side-by-side comparison of current vs Ian's tokeniser
- [x] Three-way validation ablation (current / Ian / hybrid) — Section 8.1; all within 0.5 points
- [ ] Confirm decision: keep the current tokeniser (recommended)
- [ ] Decide vocabulary min. frequency (ours 2 vs Ian's 1) — ask Ian

## Environmental impact (Description 2)
- [x] Harness logs every run (incl. helper scripts and additional analyses)
- [x] Carbon intensity: UK DESNZ 2026 factor, 130.96 gCO2e/kWh; recomputed for all rows
- [x] DEVICE_PROFILE switch (laptop / desktop) + sensitivity table
- [x] Superseded and additional-analysis runs reported as their own stages
- [x] Tables 1 and 2, wasted-compute ratio, 10×/100× scaling, figures (Section 9)
- [x] Section 9.8 written report updated to the final log (615 rows, 29.3 Wh, 3.8 gCO2e)
- [ ] Section 9.8 is ~1,270 words; the brief *suggests* 500–800 (excluding tables) — trim?
- [ ] Optional: measured CPU power with `measure_power.py` (needs your password)
- [ ] Decide whether Ian's own logged compute (~5.1 Wh) should be added to the group total (currently reported as excluded)

## Reproducibility (10 marks)
- [x] Notebook runs end to end without errors; cached re-execution ~1 min
- [x] Pinned requirements.txt
- [x] Selected checkpoints for every final model and seed
- [x] README updated (results, configuration, carbon factor, device profile, outputs, references)
- [x] Cross-check with Ian's independent pipeline (Section 8.5)
- [ ] Decide on one submission structure with Ian (notebook vs his src/ package)

## Submission and communication (5 marks)
- [ ] 8–10 minute group video (design, comparisons, imbalance, extension, limitations, each member's contribution)
- [x] Citations: DESNZ 2026 factor and Ian's pipeline credited in README
- [ ] Check Moodle for deadline and AI-use policy statement requirements

## Git
- [x] Branch Edwin_work_1206: pre-change results + code-change commit
- [x] Regenerated results, analyses and write-up pushed (this commit)
- [ ] Merge plan with Ian's branch / main
