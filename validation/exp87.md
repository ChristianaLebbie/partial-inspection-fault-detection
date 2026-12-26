# Experiment 87 | Equipment holdout and direct early-classifier comparison

**Decision.** Keep the Experiment 86 finding limited to its matched full detector. A simpler probability rule had better point estimates on every Wafer endpoint. The stopping rule never stopped early on the truck holdout.

## Vehicle-level evaluation

[SCANIA Component X](https://www.nature.com/articles/s41597-025-04802-6) provides vehicle IDs. The [plan](exp87_protocol.md) preserves the earlier truck split. There were 7,478 eligible development and 3,171 evaluation vehicles, zero shared IDs and one record per truck. Training and test trucks are separate. The fleet had been used in previous studies, so this is retrospective and cannot establish external fleet replication.

Using observed data through time step 150, predict repair by 250. Exclude earlier failures and censored negatives without follow-up to 250. This target differs from earlier 24-step warnings. The initial 52 fields represent a hypothetical inspection, not a time prefix or measured physical cost.

The minimum out-of-fold positive score was zero. A strict score below zero is impossible. All trucks required all 105 fields. Both rules detected 280/284 repairs and falsely flagged 2,604/2,887 negatives (90.20%, upper 91.40%). The high-recall full cutoff of 0.02 offered poor specificity. Zero recall loss (upper 1.53 points) followed mechanically from identical decisions. Savings and paired false-alarm tests both gave p = 1. No deployment recommendation.

## Retrospective Wafer comparison

[Wafer](https://www.timeseriesclassification.com/description.php?Dataset=Wafer) still lacks tool IDs. Check 665 abnormal and 5,499 normal traces using 400 ExtraTrees and prefix standardization. Reconstruct Experiment 86 with its frozen cutoffs. Use aeon 1.7.0 with seed 86001 for both comparators. The library can reseed estimators. Its [TEASER](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.classification.early_classification.TEASER.html) requires at least three checkpoints to fit consecutive decisions, so it also receives a 38-sample checkpoint. Earliest actual decision is 76 for both comparators, final decision 152. The probability comparator uses its default 0.85 confidence with one decision. Both can announce positives early. This is a system comparison, not a controlled isolation of the stopping mechanism.

| Method | Detected | False alarms | Mean readings |
|---|---:|---:|---:|
| Full detector |657|33|152.00|
| Normal-only stop |657|16|85.01|
| Probability threshold |661|13|79.19|
| TEASER |650|12|83.93|

Relative to TEASER the proposed rule gained seven detections and lost none (exploratory two-sided paired p = 0.015625), adding four alarms (p = 0.125) and 1.09 readings on average. Relative to probability threshold it gained two and lost six (p = 0.2891), adding four alarms and removing one (p = 0.375). These secondary tests are unadjusted. The prespecified full-detector checks remain in [Experiment 86](exp86.md).

## Originality

[TEASER](https://arxiv.org/abs/1908.03405) already learns when predictions are safe. [Prior cost-sensitive work](https://antoinecornuejols.github.io/publications/PUBLIES/ECML-15-early-classification.pdf) models the costs of errors and waiting. Restricting early exits to negative predictions guarantees a subset of the full detector's alarms by construction, with no automatic protection against missed faults. These comparisons do not support a claim of algorithmic priority or general superiority. The zero cutoff illustrates why the single lowest positive score is fragile. A future comparison should freeze a loss budget on separate calibration machines, include the simpler probability rule, and evaluate on an untouched fleet with physical measurement costs.

## Reproduce

Run `python experiments/exp87_trucks.py` from the project root with Component X training files under data/scania. Run `python experiments/exp87_wafer.py PATH_TO_WAFER_ZIP` in an environment with aeon 1.7.0, scikit-learn 1.9.1, NumPy, pandas and SciPy. See [vehicle counts](../results/exp87_trucks.csv) and [paired Wafer counts](../results/exp87_wafer.csv). No raw records or vehicle IDs are published.
