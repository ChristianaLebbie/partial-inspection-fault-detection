# Experiment 90 | Ranking and alarm transfer

**Decision.** Stop tuning on the official test split. The candidate ranked cases better overall but failed at its frozen alarm threshold. No claim of operational superiority or algorithmic priority follows.

## What changed

[Experiment 89](exp89.md) froze models, vehicle assignments and cutoffs. This retrospective audit reuses the same labels. For [Component X](https://researchdata.se/en/catalogue/dataset/2024-34/3) each decision uses the last available record and all fields. Cases are classes 1–4. No partial-inspection or cross-site inference.

| Model | Validation ROC-AUC | Test ROC-AUC | Test average precision | Frozen detections | Frozen false alarms |
|---|---:|---:|---:|---:|---:|
| Prior |0.674|0.691|0.071|12/142|75/4,903|
| Average |0.722|0.762|0.105|0/142|1/4,903|

The exploratory paired DeLong difference in test ROC-AUC was +0.07138 (95% CI 0.04122 to 0.10154, two-sided p = 0.00000350). The calculation pairs scores within each vehicle, assumes independent vehicles and conditions on fitted systems. No adjustment for choosing the question after Experiment 89. The training samples and features both changed, precluding attribution to one feature.

At most 49 false alarms on these test negatives allowed 11 detections versus nine, a +1.41 point difference (paired stratified bootstrap 95% interval −2.11 to 7.04 points). At most 22 allowed eight versus seven. These upper envelopes use test labels. Even ideal retrospective threshold placement under 1% captured only 7.75% for the candidate. Monotone recalibration cannot reverse the ordering. This explains why calibration alone cannot meet the earlier 10% sensitivity target.

## Distribution and calibration

A five-fold split classifier distinguished validation from test by final sensor values (ROC-AUC 0.999999) but barely by age and visit count (0.493). Field 272_0 had a two-sample KS distance of 0.788. These associations cannot identify a physical cause or distinguish preprocessing from fleet differences. Negative score KS distances were 0.358 for the candidate and 0.087 for the prior detector.

Resampling validation negatives 3,000 times and transferring cutoffs to the fixed test records gave median candidate recall zero. With 500 repeated random partitions of the test negatives, calibration on 2,400 local negatives at 0.45% and evaluation on the remaining negatives gave median recall 5.63% versus 3.52% on the common positives. Repeated splits overlap. This simulation is not a deployment guarantee. See [bootstrap](../results/exp90_bootstrap.csv), [local calibration](../results/exp90_local.csv), [ranking](../results/exp90_ranking.csv), [paired test](../results/exp90_auc.csv), [field shifts](../results/exp90_fields.csv) and [split discrimination](../results/exp90_domain.csv).

## Contribution

The defensible contribution is a failure analysis separating full ranking, low-alarm ordering and cutoff transfer. [Prior trend-based SCANIA work](https://file.techscience.com/files/onlinefirst/2025/12.9/TSP_CMC_73492/TSP_CMC_73492.pdf) already studies recent history. This study provides no evidence that the combined model is the first of its kind. Discuss the empirical finding before further method development.

Run `python experiments/exp90.py VALIDATION_DIR TEST_DIR` after reproducing Experiment 89. The script verifies the original counts and the paired AUC estimates against scikit-learn. Thresholds fitted to test negatives remain diagnostics only.
