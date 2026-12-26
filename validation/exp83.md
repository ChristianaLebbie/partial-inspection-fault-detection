# Experiment 83 | Ranking timely truck warnings against high-scoring negatives

## Success criteria

The [Experiment 82](exp82.md) alarm union detected 37 of 664 repaired trucks strictly before repair (5.57%). It did not clear the adjusted risk limit. Require at least 38 detections and an adjusted one-sided upper confidence limit below 1% for the probability of any alarm over a comparable unrepaired truck history. Separately test superiority against the reference. Increasing the warning count by accepting more false alarms does not demonstrate better discrimination at equal risk.

## Training intervention

Retain the [SCANIA](https://www.nature.com/articles/s41597-025-04802-6) split, schedule assignments, truck-level loss, 12 training epochs, random seed and 48-dimensional GRU state from Experiment 82 for the rich-feature control. Divide each of the six observed histograms into five contiguous bands, adding the relative level and relative change of each band. The resulting 167 features use only measured groups. The first data chunk checks invariance to hidden values and future visits. A change in input width also changes parameter initialization, so compare ranking directly with the rich-feature control.

The primary rank model uses identical inputs and initialization. Beginning with epoch four, compare each repaired truck's strongest score strictly within the 24-step pre-repair window to the top 5% of negative truck peaks in its mini-batch (round up). Add 0.15 times the mean softplus of negative peak minus timely peak across pairs. The loss targets high-scoring negatives without assigning repeats from a single truck separate ranks. The 5% refers to the training subset and is not the operating alarm limit. Batches are grouped by length for padding, so these are local hard cases. Repeat with initialization seed 83003 instead of 82001. Only the seed changes.

## Calibration and controls

Fit on 9,420 trucks, calibrate on 6,346 negative trucks and evaluate on 664 repaired and 6,401 unrepaired trucks. The two schedule replays are random and time phase. Either counts each truck once across the two replays, not a third deployment path. Timely warning requires 0 < time to repair ≤ 24, with a secondary 6–24 endpoint. No calendar-day interpretation is implied.

For a fixed score take each truck's maximum over visits and both schedules, use the 51st largest negative calibration peak and require strict exceedance. For a fixed procedure under independent identically distributed negative truck histories the probability of exceeding 1% population risk is at most 0.047063 over calibration draws. See [Experiment 75](exp75.md). The assumptions do not automatically hold for operator clusters, shifted schedules or changing observation horizons.

Three shared-threshold combinations use 1,200 pilot negatives to normalize each component by its 99th percentile and the remaining 5,146 negatives for a fresh order-statistic cutoff using the same 1% and 5% criteria. Ranks combines the two ranking seeds. Trees_rank combines Experiment 79, context and rank. All also includes the repeat, truck and rich models. Maximum score fusion commutes with the maximum across visits. Six diagnostic supplements add the rich, rank or repeat alarms to Experiment 82 using the 11th or 31st largest negative calibration peak. These nested unions have no inherited joint calibration guarantee.

The aggregate checker computes exact one-sided upper risk limits with error 0.05 divided by 19 over the 19 union risks, including controls. It applies Holm adjustment across 18 exact two-sided paired early-warning comparisons against Experiment 82. Gains and losses count distinct repaired trucks. Tests versus the earlier truck model and the rich model are exploratory mechanism comparisons. Repeated development on the same fleet limits external and confirmatory interpretations.

## Publication assessment

[Partial AUC optimization](https://proceedings.mlr.press/v28/narasimhan13.html) already focuses on ranking in restricted false-positive regions. [TimeMIL](https://proceedings.mlr.press/v235/chen24af.html) treats temporal classification through multiple instances, and [industrial failure detection](https://www.sciencedirect.com/science/article/pii/S1474034626007718) has used related methods. The paired logistic term here is a surrogate, not an exact partial AUC optimizer. The targeted literature review cannot establish publication priority.

The empirical question is whether ranking a peak inside the required warning window against the hardest negative trajectories adds benefit under simulated partial inspection after truck-level risk calibration. Evidence for this requires comparison against rich with fixed inputs and a second initialization. The statistical calibration method, recurrent model and general ranking idea are prior art.

## Reproduction

Run python experiments/exp83.py with the Experiment 82 environment, then python experiments/exp83_eval.py using the local [Experiment 81](exp81.md) and [Experiment 82](exp82.md) caches. Run python experiments/exp83_check.py for aggregate checks. The scripts publish [counts](../results/exp83_results.csv), [paired outcomes](../results/exp83_pairs.csv), [risk bounds](../results/exp83_audit.csv) and [adjusted tests](../results/exp83_tests.csv). Truck-level caches remain local.

## Decision and measured results

**No tested rule met both criteria.** The reference replay matched the original aggregates. The checker verified 57 operating points and 486 paired comparisons. Of the 19 rules, the highest warning count with an adjusted upper limit below 1% was 31 for Experiment 80. The table reports percentages for false alarms and their upper limits.

| Policy | Random | Phase | Either / 664 | Lead ≥6 | FP / 6,401 | Observed % | Adjusted upper % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Experiment 80 |27|23|31|27|40|0.625|0.954|
| Experiment 82 |32|27|37|32|59|0.922|1.308|
| Rich |19|22|24|23|42|0.656|0.991|
| Rank |7|10|12|11|40|0.625|0.954|
| Repeat |9|13|15|8|43|0.672|1.010|
| Repeat supplement k=10 |36|29|40|34|62|0.969|1.363|
| Rich supplement k=30 |38|40|49|43|77|1.203|1.635|

The 40-warning supplement reached 6.02% sensitivity. Its three additional warnings cost three more false-alarm trucks (paired p = 0.25, adjusted p = 1). The 49-warning rule gained 12 with no losses (Holm p = 0.00635) but exceeded the observed alarm limit. A nested extra rule cannot remove alerts, so this is not evidence of superior discrimination at the required risk.

Ranking hurt the matched control. The first run gained two timely detections and lost 14 against rich (exploratory paired p = 0.00418). The repeat gained five and lost 14 (p = 0.0636). Both declined. Reject this ranking objective for deployment. These data do not establish why it declined or an original superior method.

### Why another threshold cannot fix these scores

Run python experiments/exp83_thresholds.py for the [retrospective feasibility check](../results/exp83_thresholds.csv). For 6,401 negatives the adjusted one-sided upper limit is below 1% for at most 42 false-alarm trucks. For each scalar model, even an oracle allowed to see the test outcomes cannot use a strict threshold below the 43rd highest negative peak without exceeding that cap. Count the timely positive peaks above that value. Conversely, to detect at least 38 repairs every negative tied with or above the 38th highest timely positive peak must trigger.

None of the eight individual score streams can meet both targets with one cutoff. The best, context, can reach 35 warnings at the cap and requires at least 52 false-alarm trucks for 38 warnings. Rank requires 144. These are retrospective limits on this specific sample and adjusted test, not thresholds for use, a general impossibility theorem, or evidence against all multivariate combinations.

**Implication for the thesis.** The substantive finding is that optimizing warning peaks improved a matched per-visit model in Experiment 82, but adding a second penalty for high negative peaks did not sustain that improvement. Future work should first establish whether additional independent fault information is available, such as diagnostic codes or verified onset times, then test a frozen rule on a new fleet. Reusing the same evaluation outcomes to choose thresholds cannot close the demonstrated gap for these fixed scores.
