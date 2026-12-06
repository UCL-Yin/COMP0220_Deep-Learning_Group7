Build and compare models using disaster-related tweets, images and both
modalities. Complete Parts A and B; stronger groups may complete one
research extension in Part C. Use small text networks and a frozen image
encoder to keep training affordable.

# Dataset and model setup

Use CrisisMMD version 2.0 and the official task-specific agreed-label
TSVs \[1, 2\]. Each example pairs an image with a tweet; predict the
label column. Keep official split membership and identical examples
across models.

  ----------------------------------------------------------------------------
  **Task**                          **Train**    **Validation**    **Test**
  -------------------------------- ------------ ---------------- -------------
  A Informativeness                   9,601          1,573           1,534

  B Humanitarian                      6,126           998             955
  ----------------------------------------------------------------------------

Preserve tweet_id and image_id as strings. The teaching team should
apply consistent exclusions for missing or invalid images.

-   Images: freeze ImageNet-pretrained ResNet18 in evaluation mode and
    cache 512-dimensional features using its prescribed preprocessing
    \[3\].

-   Text: use 128-dimensional embeddings and TextCNN or a one-layer
    BiLSTM. Build a training-only vocabulary; start with a 64-token
    limit.

-   Fusion: concatenate image and text features, then use a small MLP.
    Train each task afresh; start with Adam, batch size 64 and at most
    20 epochs.

With cached features, an 8 GB RAM CPU is the target; a 4--8 GB GPU is
optional. Allow about 10 GB disk space. The teaching team should provide
the cache and pilot runtime before release.

# Part A Binary classification

Predict informative or not_informative. Compare a majority-class
baseline, text only, image only and simple fusion. Then replace the
fusion model's TextCNN with BiLSTM, or vice versa, while keeping its
image branch and classifier fixed.

Report macro-F1, accuracy, informative-class precision/recall, a
confusion matrix, trainable parameters and training time. Discuss six
examples where fusion helps or fails, using available cases if fewer
exist.

# Part B Five class classification

Use the official categories: affected_individuals;
infrastructure_and_utility_damage;
rescue_volunteering_or_donation_effort; other_relevant_information; and
not_humanitarian.

Train text-only, image-only and fusion models. Compare ordinary
cross-entropy with one imbalance intervention, such as class-weighted
loss or a weighted sampler, keeping the fusion architecture and budget
fixed. Compute weights from training labels only.

Report macro-F1, weighted-F1, accuracy, per-class scores and confusion
matrices. Analyse at least four errors and the trade-off between common
and rare classes. The affected_individuals test class contains only nine
examples; show the number classified correctly as well as F1.

# Part C Research extension

Choose one option. State a hypothesis, compare against a baseline and
include a controlled ablation. Experimental quality determines credit,
including when the proposed change fails to improve performance.

## C1 Missing modalities

Use Part A's official splits. Compare simple fusion with gated fusion or
modality dropout, plus an ablation. Test complete inputs and 25%/50%
missing images or text. Use identical fixed masks, zero missing
representations and supply availability indicators. Tune on validation
conditions; report macro-F1 for each condition.

## C2 Generalisation to a new disaster

Regroup Part A by event: train on Harvey, Irma, Maria, Iraq-Iran and Sri
Lanka (10,399 pairs); validate on California (1,195); test on Mexico
(1,114). Check tweet/image overlap. Train fresh models with a
source-only vocabulary. Compare single modalities, simple fusion and one
change such as event-balanced sampling. Keep Mexico out of model
selection.

## C3 Separate text and image labels

Use official all-label informativeness splits (13,608/2,237/2,237). Map
label_text and label_image to both informative, text only, image only or
neither. Compare independent predictions, a four-class fusion head and
two binary fusion heads with summed losses. Report four-state macro-F1,
each head's macro-F1 and joint correctness. Label disagreement does not
establish factual contradiction.

These are course-defined evaluations. Related papers \[4, 5\] use
different targets or splits.

# Evaluation rules

-   Fit preprocessing and loss weights on training data only. Select
    settings/checkpoints by validation macro-F1, with early-stopping
    patience 3. Use test data only for final evaluation.

-   Run final learned-model comparisons with seeds 0, 1 and 2; report
    mean and standard deviation. Include Part C's baseline, improved
    model and ablation. Keep budgets comparable.

-   Retain predictions/probabilities. Compute macro-F1 over all classes.
    Choose confusion-matrix runs by median validation macro-F1 before
    inspecting test results.

# Published baseline comparison

Ofli et al. \[2\] report the following test accuracies. Their text CNN
uses pretrained word vectors and their image model uses VGG16. Keep
these literature values separate from your runs and explain
architectural or preprocessing differences.

  ------------------------------------------------------------------------
  **Published model**                    **Binary         **Five-class
                                        accuracy**         accuracy**
  --------------------------------- ------------------ -------------------
  Text CNN                                80.8%               70.4%

  Image VGG16                             83.3%               76.8%

  Text and image fusion                   84.4%               78.4%
  ------------------------------------------------------------------------

Compare these values using accuracy; report your macro-F1 separately.
Marks reward fair experiments and sound analysis, rather than exceeding
a published score.

# Submission and assessment

Work in the groups allocated on Moodle. The deadline, coursework
contribution to the module grade and AI-use policy are also confirmed
there.

-   Code with data loading, preprocessing, models, training/evaluation
    scripts and dependencies.

-   README with preparation, exact CPU/full-run commands,
    configurations, seeds and hardware. Include a selected checkpoint
    per compulsory task or a download location.

-   CSV/JSON results, per-example predictions, learning curves and
    confusion matrices. Record model, seed, validation macro-F1,
    selected epoch, test scores, trainable parameters and training time.

-   An 8--10 minute group video covering design, comparisons, imbalance,
    any extension, limitations and each member's contribution.

Cite reused code, models and papers, preserve relevant licences and
follow the module AI-use policy. Submit code and results without the raw
image archive.

  -----------------------------------------------------------------------
  **Assessment criterion**                                  **CW marks**
  --------------------------------------------------------- -------------
  Part A Binary models and architecture comparison               30

  Part B Five-class models and imbalance analysis                25

  Part C Hypothesis, controls and ablation                       15

  Evaluation and error analysis                                  15

  Reproducibility                                                10

  Communication and contributions                                 5

  Total                                                          100
  -----------------------------------------------------------------------

Parts A and B are compulsory. Part C is optional and carries 15 marks;
omitting it leaves those marks unclaimed. Unsuccessful model changes can
earn full extension credit when the experiment and conclusions are well
justified.

# Core reading and resources

\[1\] Alam et al. (2018), ICWSM. [[CrisisMMD dataset and official
downloads]{.underline}](https://crisisnlp.qcri.org/crisismmd)

\[2\] Ofli et al. (2020), ISCRAM. [[Analysis of Social Media Data using
Multimodal Deep Learning for Disaster
Response]{.underline}](https://arxiv.org/abs/2004.11838)

[[Author baseline
code]{.underline}](https://github.com/firojalam/multimodal_social_media)

The author code uses Python 2.7; treat it as a reference and implement
in modern PyTorch.

\[3\] [[Torchvision ResNet18 weights and
preprocessing]{.underline}](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

\[4\] Abavisani et al. (2020), CVPR. [[Multimodal Categorization of
Crisis Events in Social
Media]{.underline}](https://arxiv.org/abs/2004.04917)

\[5\] Teng and Ohman (2025), NLP4DH. [[Informative Classification of
Ambiguous
Tweets]{.underline}](https://aclanthology.org/2025.nlp4dh-1.23/)
