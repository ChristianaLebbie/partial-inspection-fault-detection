# Experiment 81 | Incomplete follow-up and shared alarm calibration

## What must improve

The [Experiment 80 context extension](exp80.md) detected 31 of 664 repairs (4.67%) across the two simulated paths and raised 40 false-alarm trucks. At least 32 distinct warnings strictly before repair are required to exceed that sensitivity. Check both schedules as well as their union. The 1% endpoint is the risk of any alert over a comparable observed history on a truck with no recorded repair. It is not an alarm rate per visit or a lifetime guarantee.

## Design

The [SCANIA Component X dataset](https://www.nature.com/articles/s41597-025-04802-6) contains histories that end without observing repair. A negative training visit close to the end of follow-up may lack the full 24 time steps needed to determine its future outcome. Test how the definition of a fitting negative affects a context classifier. Do not change the evaluation endpoint or remove short histories from testing.

Reproduce the split, partial observations, difficult training cases and ensemble seeds of Experiment 80. All classifiers see masked histories. The current model uses only the current inspection, group and time. The historical model adds previous readings, ages and rates of change. The context model adds visit timing and truck specifications. The three approaches to fitting the context model share all positive training examples.

* **context** uses the original training labels and equal weights.
* **complete** retains negative training examples only when the remaining recorded follow-up exceeds 24 steps. The strict boundary also excludes exactly 24.
* **weighted** multiplies each negative training weight by remaining follow-up divided by 24, clipped to [0,1]. Positive weights stay at one. This is a heuristic sensitivity analysis. It neither estimates the censoring distribution nor guarantees unbiased labels. Remaining follow-up is used only during fitting. It is never a prediction input.

Each ensemble averages four randomized XGBoost models. The two simulated inspection paths use the random and time-phase rules from [Experiment 79](exp79.md). For each truck, the union counts a warning on either path once. It is not the performance of a single deployed schedule. Lead time is measured in anonymized time steps. The primary window is greater than zero and at most 24 steps before repair. A secondary endpoint requires at least six steps.

## Calibration and comparisons

The reference exp79 is the maximum of current and history at each visit. The reference exp80 accepts either the exp79 or the original context alarm after each has been calibrated separately. The new joint, complete_joint and weighted_joint policies use the maximum of exp79 and the corresponding context score before setting a single threshold. The blend and complete_mix arms average the two scores at each visit. The two add_ arms use separately thresholded alerts, like exp80. They do not inherit single-threshold calibration protection.

For each shared rule, compute the maximum across visits and both paths for each of 6,346 negative calibration trucks. Trigger strictly above the 51st largest maximum. For a fixed model under independent identically distributed negative histories, the probability over calibration samples that population risk exceeds 1% is bounded by P(Binomial(6346,0.01) ≤ 50) = 0.047063. See [Experiment 75](exp75.md). This is a per-rule bound. It excludes changes in follow-up, operator dependence, new schedules and post-selection guarantees.

On 6,401 negative test trucks, show one-sided exact upper confidence limits for individual policies and Bonferroni-adjusted limits over the 14 reported union risks. Compare nine alternatives with exp80 using exact two-sided paired tests on distinct repaired trucks warned before repair. Apply Holm correction across nine tests. Additional endpoints and paths are descriptive. Reuse of prior SCANIA results makes the whole analysis exploratory. No new fleet has been enrolled.

## Publication boundary

[Right-censored classification](https://www.mlsabook.com/18-ipcw-reductions.html) and [censoring weights](https://pmc.ncbi.nlm.nih.gov/articles/PMC11785332/) are established. The simple exposure weight here is different from inverse-probability weighting. [Recent feature summaries on SCANIA](https://doi.org/10.32604/cmc.2025.073492), [classifier fusion](https://people.sabanciuniv.edu/~berrin/cs512/reading/kittler-combining.pdf) and [order-statistic threshold calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) also have prior art. The empirical question is whether partial follow-up in training and the order of merging versus calibrating alarms explain changes in timely warnings at a common truck risk target. No first-in-literature claim follows from the targeted review.

## Reproduction

Use the Experiment 80 environment and original SCANIA training files. Run python experiments/exp81.py. This writes the aggregate results and an ignored local cache in results/predictions, with truck-level maxima and cohort masks. Run python experiments/exp81_check.py for aggregate verification and python experiments/exp81_frontier.py for a diagnostic risk sweep using the cache. The sweep includes nominal targets above 1% only to illustrate the sensitivity cost of the limit. They are ineligible for the main decision. The script exp81_eval.py can regenerate aggregate counts from the cache. No raw records or cache are published.

[Operating points](../results/exp81_results.csv) · [Paired counts](../results/exp81_pairs.csv) · [Risk audit](../results/exp81_audit.csv) · [Adjusted tests](../results/exp81_tests.csv) · [Risk sweep](../results/exp81_frontier.csv)

## Results and recommendation

**Keep Experiment 80 as the reference.** The primary experiments failed to improve on 31 repairs. The closest alternative, adding the weighted classifier to Experiment 79, warned on 30 with 43 negative trucks flagged. Full-follow-up filtering removed 13,163 of 80,479 training examples and retained all 10,196 positive examples. In isolation it reduced the context classifier from 20 detections to 13. Weighting yielded 17. Joint calibration of the original scores found 23, versus 31 when retaining separate thresholds.

| Policy | Random | Time phase | Either | Lead ≥6 | False alarms / 6,401 |
|---|---:|---:|---:|---:|---:|
| Experiment 80 |27|23|31|27|40|
| Joint |18|18|23|19|30|
| Complete joint |14|13|14|13|29|
| Weighted joint |13|13|17|14|34|
| Blend |20|18|24|21|29|
| Complete mix |18|15|21|18|28|
| Add complete to 79 |25|22|28|24|46|
| Add weighted to 79 |26|21|30|24|43|

No original alternative was statistically superior. Seven comparisons had adjusted p below 0.05 in the direction of fewer warnings. The blend produced seven fewer warnings with no gains (adjusted p = 0.046875). Comparing counts alone obscures the lower alarm costs of some alternatives.

## Exploratory checks after the primary tests

Run python experiments/exp81_scale.py using the local cache. [Score scaling](../results/exp81_scale.csv) used 1,200 randomly chosen negative calibration trucks to estimate a 99th percentile for each score, then divided by those scales and set a joint threshold on the other 5,146. The pair, trio and all-model versions found 23, 22 and 23 repairs. None exceeded the benchmark.

[All supplemental alarms](../results/exp81_supplements.csv) include adding separately thresholded models to the existing Experiment 80 policy. The final sweep tests the current, weighted and complete models with k in {0,5,10,20,30}, using the (k+1)th largest negative calibration maximum with strict exceedance. Earlier warnings cannot be removed by this construction. This favors improved counts while spending more false-alarm capacity. These choices were explored after seeing prior results. The previous 14-rule and intermediate 22-rule intervals apply only to those families. The final upper37 column uses a Bonferroni sensitivity analysis for 14 original plus 23 supplemental union risks. It cannot remove adaptive selection bias.

| Exploratory supplement | Random | Time phase | Either / 664 | Lead ≥6 | False alarms | Observed rate | Upper 95% | Upper across 37 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete, k=30 |29|23|32 (4.82%)|28|42|0.656%|0.848%|1.019%|
| Current, k=30 |31|26|35 (5.27%)|30|55|0.859%|1.075%|1.265%|

The complete supplement gave one additional warning for two extra false-alarm trucks. The current supplement gave four additional warnings for 15 extra false-alarm trucks. Exact two-sided paired p values were 1.00 and 0.125 respectively before adjustment. Neither improvement is statistically established. No tested improvement simultaneously exceeded 31 detections and cleared the 1% adjusted risk limit. A post hoc union does not inherit either component's population guarantee.

**Paper implication.** Incomplete follow-up and alarm combination are different issues. Correcting the former with these simple heuristics did not solve the latter. A higher observed sensitivity from adding alerts can reflect additional false alarms rather than improved discrimination. The defensible contribution is a controlled negative finding and an explicit estimate of that trade-off. The current supplement still missed 629 repairs. Before claiming operational benefit, freeze a candidate and compare it with a threshold-matched reference on a new independent fleet.
