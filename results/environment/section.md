## Environmental Impact of Model Development

### Boundary and method

The ledger covers local feature preparation, provisional work, agreed-split training, evaluation, replay and artefact production. Downloading the original data, routine writing, typesetting, delivery copying, monitors and hardware manufacture are excluded. We timed jobs on the AMD Ryzen 9 9950X3D and NVIDIA GeForce RTX 5080 workstation (61.6 GiB RAM). Without a wall meter, we estimated energy from hours multiplied by active watts and facility overhead. The central CPU-only estimate uses 28% of 170 W plus 8 W for RAM. GPU jobs use 18% of CPU reference power and 30% of 360 W, plus RAM. We used 1.10 for facility overhead and an illustrative UK intensity of 200 gCO₂e/kWh. Neither the physical site nor the hourly grid mix was verified.

### Computational activity

The 178 jobs include 2 debug, 88 exploratory, 81 final and 7 failed. They accumulated 13.6 job-minutes and 387 training epochs. We retained 89 historical records, including 36 superseded fits and one shared image extraction. The agreed workflow added 89 jobs. Six earlier durations were recovered from shell timings. Known simultaneous jobs share RAM and respect processor power limits. Two earlier CPU previews without precise start times received an incremental CPU charge.

### Energy and emissions results

Central electricity was 0.0325 kWh, or 0.00649 kgCO₂e. Joint sensitivity scenarios give 0.00666–0.0909 kWh and 0.000666–0.0364 kgCO₂e. They vary utilisation, RAM (4–16 W), overhead (1–1.25) and electricity intensity (100–400 gCO₂e/kWh). Final training accounted for 48.4% of group electricity. The largest family allocation was text_cnn in the agreed workflow (0.00439 kWh). Failures plus unreported exploration consumed 0.00582 kWh, or 21.5% of the 0.0271 kWh spent on training. This indicator includes discarded preliminary analyses.

### Relationship with model performance

Only agreed-split test predictions enter the comparison. In A, CNN fusion changed macro-F1 by +0.043 against the image baseline. Its marginal cost was 0.0431 gCO₂e per 0.01 increase in F1. Its direct efficiency was 430 F1/kWh or 2,150 F1/kgCO₂e. In A, CNN fusion exceeded LSTM fusion in complete-input F1 with lower estimated emissions. In C, whole-modality dropout changed complete-input F1 by -0.005 against the ordinary gate. Across incomplete conditions the mean gain was +0.007, with a paired 95% interval from -0.003 to +0.017. Three learned seeds support reliability; the deterministic prior needs one run.

### Scaling analysis

We held 97.9 s fixed, including timed setup, failed startup and all 10.4 s of video production. The remaining 716 s cover data-dependent passes or mixed jobs without finer timers. Scaling both split populations by 10× or 100× retains their relative size, configuration count, epochs, hardware and seeds. Unseparated startup can inflate the projection, while cache or memory pressure can reduce throughput. Doubling the seeds and configurations would quadruple training search work at a given dataset size. Stored features grow with sample count and embedding width.

### Mitigation and reflection

The frozen cache covered 18,082 images once. Selecting agreed IDs avoided repeating the encoder for each model and seed. Saving scored predictions supported bootstrap intervals and review analysis without another fit. Validation stopping ended 33 of the 34 official fits early. The clearest avoidable expense was fitting preliminary models before confirming the required splits. A small label-contract check and a versioned split manifest would have caught the mismatch before training. An agreed-only repeat retaining the shared extractor would require about 0.255 kWh at 10× under the same assumptions.
