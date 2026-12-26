# Experiment 88 | Protecting detections when stopping an inspection early

**Decision.** Only the reading-savings criterion passed on new SCANIA vehicles. The detector missed 133 of 136 positive cases even with every field available. Early stopping cannot recover those misses. Do not deploy or claim superiority across equipment.

## Independent vehicles

The [plan](exp88_protocol.md) was committed at d37cb82 before evaluating outcomes. The official [SCANIA Component X](https://researchdata.se/en/catalogue/dataset/2024-34/1) validation files were newly acquired for this project. All 5,046 IDs were unique and none appeared among 23,550 training vehicles. This is held-out vehicle evidence within the same source. It does not establish transfer to another site. Prior development used the training fleet repeatedly. Reserve this validation result as a one-time comparison.

Following the [class definitions](https://snd.se/en/catalogue/download/dataset/2024-34/2?filename=Scania_component_X_PdM.pdf&isDoc=y), use the final available observation, labels 1–4 versus 0. This is a 48-step endpoint. Experiment 87 used a different age and horizon, so its rates cannot be compared directly. The 105 columns include histogram bins. Savings measure current fields skipped, assuming stored history and equal field costs. Real sensors may return multiple bins together.

## Method

The old minimum-positive threshold can collapse to zero. Instead, on a separate stopping-calibration split, assign the prefix score to a positive case if the full detector catches it and infinity otherwise. A stop below threshold then loses exactly the full detections below that threshold. Use a binomial order statistic for a 2-point incremental loss budget and the two conservative caps in the protocol. This is a training choice under a potential distribution shift, not a guarantee. The full detector is separately calibrated on 4,272 negatives. Even on stopping calibration it caught only 17 of 455 positives.

The model uses time, interval and per-time differences from the preceding reading. Training uses all eligible positive visits and a 5% negative sample. Each calibration truck contributes one randomly chosen positive visit if available, otherwise one negative. Official validation uses final observations. Calibration prevalence and timing therefore need not match the evaluation population. Full and prefix models use the same decisions across all four rules in this replay.

| SCANIA rule | Stops | Fields saved | Detected / 136 | False alarms / 4,910 |
|---|---:|---:|---:|---:|
| Full |0|0%|3|45|
| Minimum positive |1|0.01%|3|45|
| Confidence below 0.15 |980|9.80%|3|45|
| Loss budget |2,830|28.31%|3|43|

### Five primary checks

One-sided 99% limits, Bonferroni family error at most 5% under independent representative vehicle sampling.

- Mean savings exceeded 10%. Lower bound 27.48%. The log10 p-value is −701.34, which rounds to zero on the ordinary numerical scale.
- Two fewer false alarms, exact paired p = 0.25.
- No lost detections observed. The loss upper bound is 3.33 points, above 2. Even zero losses require at least 228 positive records for this check.
- Observed false alarms 0.876%, upper bound 1.238%, above 1%.
- Recall 2.21%, lower bound 0.322%, below the 10% floor.

## Wafer and prior work

The retrospective Wafer check has 97 abnormal training traces. At least 149 independent positives would be needed to allow even zero empirical losses in the 95% calibration calculation. Out-of-fold scores are also dependent. The rule disabled early exits, yielding 657 detections, 33 false alarms and 152 readings. The [Experiment 87](exp87.md) probability classifier achieved 661, 13 and 79.19 respectively. TEASER achieved 650, 12 and 83.93. The normal-only confidence control here differs from the two-sided aeon classifier.

[Fast yet Safe](https://openreview.net/pdf?id=hACHuDzi1U) already studies relative early-exit risk and [TEASER](https://arxiv.org/abs/1908.03405) learns exit safety. The narrow proposal is a positive-class loss score for normal-only inspection exits with a separate alarm limit and detection floor. This targeted review establishes no priority. The evidence supports a failure analysis: a low incremental loss can coexist with a detector that misses nearly every target. A future study should first qualify full detection on development-only trucks using validation-like censoring, then compare stopping rules on a different untouched cohort.

## Reproduction

Use Python 3.11 with pandas, NumPy, SciPy, scikit-learn and XGBoost. Keep the training files under data/scania. Obtain validation_labels.csv and validation_operational_readouts.csv from the version 1 data directory. SHA-256 respectively:

- AD876C95C3696F4CFCA2D76212AD6BB3CAC6B2D2950A4AEAF218EE8B1548D08C
- 1E1597EEC866588C2AD95EB923555AD719C64B3697D9140F9CEC6809349809AF

Run from the repository root:

```
python experiments/exp88.py PATH_TO_VALIDATION_DIRECTORY
python experiments/exp88_wafer.py PATH_TO_WAFER_ZIP
python experiments/exp88_check.py
```

[Truck results](../results/exp88_trucks.csv) · [Split audit](../results/exp88_split.csv) · [Wafer results](../results/exp88_wafer.csv). Checks verify aggregate arithmetic and calibration boundaries. No vehicle-level data published.
