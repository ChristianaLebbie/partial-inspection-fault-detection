# Experiment 74 | Can the alarm threshold travel with the inspection rule?

**Finding.** The decision-preserving stopping rule transferred, but thresholds often failed when operating conditions changed. Recalibrating with normal target observations reduced false alarms. The cost was sometimes substantial missed detection. This is a retrospective operating-point study, not a deployment certificate.

## Design

Use [Experiment 73](exp73.md) fitting partitions and integer scores. Evaluate a single sensor group and a three-group sum separately. Keep the fitted score functions fixed while changing thresholds. Three-group replay stops when the remaining groups cannot change the decision. Every active replay checks exact agreement against full scoring at its own cutoff. This protects the decision at that cutoff, never a different threshold's detection count.

Remove duplicate robot test traces before splitting, so LP2 and LP4 totals differ from Experiment 73. Fit on one source task and use another for the transferred threshold. For hydraulics, fit on cycles 1–1323 and use 1324–1764 for the original threshold. In each target test pool, split into four stratified folds and use only verified normal examples from the other three folds for local calibration. Repeat with seeds 7401–7420. No evaluated observation sets its own threshold. These repeated splits share data and can include later observations. They measure sensitivity to calibration samples, not 20 independent trials. Sensor readings and axis pairs count as different acquisition units across datasets.

| Rule | Cutoff for strict exceedance |
|---|---|
| source | Maximum negative score in the original calibration pool |
| local | Maximum normal score from held-out target calibration examples |
| margin | Local maximum plus the interquartile range of the same local normal scores, a heuristic |
| np95 | Order statistic for a 1% false-positive target and 5% violation probability under independent, identically distributed calibration negatives. Defer when insufficient. |

The order-statistic rule takes the largest nonnegative k such that P(Binomial(n, 0.01) ≤ k) ≤ 0.05 and uses the (k+1)th largest normal score. Even k=0 needs 299 independent normal calibration observations because 0.99^299 ≤ 0.05. This is a single fixed-model condition. It does not cover joint selection, repeated machine cycles or distribution shift. All small-sample np95 tests deferred every observation. Missing outcomes are not zero errors.

## Matched results

Mean counts over 20 splits. The table includes both hydraulic configurations to show the trade-off. See [all comparisons](../results/exp74_comparison.csv) for the other single-axis controls.

| Target and groups | Faults / normals | Source TP / FP | Local max TP / FP | Margin TP / FP |
|---|---:|---:|---:|---:|
| LP1, three |67 / 21|37 / 0|67 / 1.40|64.10 / 0|
| LP2, three |26 / 20|26 / 19|24.10 / 1.15|15 / 0|
| LP4, three |92 / 24|92 / 24|91 / 1.15|91 / 0|
| Accumulator, three |408 / 33|240 / 1|195.45 / 1.15|46.65 / 0|
| Accumulator, PS1 |408 / 33|235 / 0|397.70 / 1.20|341.90 / 0|

All three-group margin runs produced zero observed false alarms. No three-group cutoff made a positive decision mathematically impossible. However, the hydraulic three-group recall fell to 11.4%. The one-group LP2 margin made alerts impossible in 20 of 80 folds. These outcomes preclude calling zero false alarms alone a success. LP2 is a particular challenge even with three groups. Its margin recall ranged from 50.0% to 65.4%.

**Time-ordered sensitivity.** Use the first 16 normal cycles of the hydraulic test period for calibration and the remaining 425 cycles for testing. PS1 with the margin found 356/408 faults (87.3%) with 0/17 false alarms. The source rule found 235/408 with 0/17 and the local maximum found 400/408 with 1/17. Normal cycles precede faults in this period. This ordering is not representative of a fleet. Prefer PS1 for subsequent hydraulic validation, subject to independent testing. The exploratory choice of different configurations for robots and hydraulics needs a fresh evaluation.

## Larger calibration pools

A separate sensitivity test applies empirical 1% and np95 thresholds to the same saved Experiment 69 AI4I learned follow-up scores. These are second-stage scores alone, not the Experiment 73 ensemble or the final residual alarm rule. Five held-out folds per schedule and seed yield ten paired runs of 348 positives and 9,652 negatives each.

| Rule | Mean detections | Mean false alarms | Mean per 100 negatives | Worst per 100 |
|---|---:|---:|---:|---:|
| Empirical |279.3|105.1|1.089|1.254|
| np95 |272.3|65.8|0.682|0.777|

All ten np95 runs met the observed target. Seven fewer faults were detected on average. Repeated records by system mean that the theoretical independent-sample guarantee cannot be inferred from row counts. The result is empirical.

## Contribution and prior art

[Automatic alarm setup](https://www.sciencedirect.com/science/article/pii/S0888327019306387) already studies nominal baselines and false-alarm calibration. [Neyman–Pearson classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) addresses order-statistic control and [residual-capacity certificates](https://www.mdpi.com/2227-7390/14/13/2343) address lossless stopping. Neither local thresholds nor the stopping principle should be claimed as new here.

The paper candidate is a paired analysis that separates three questions. Does buying fewer groups change the reference decision? Does the reference threshold transfer? How much detection survives recalibration? LP4 demonstrates perfect decision reproduction alongside 24 false alarms in 24 normal cases before recalibration. The hydraulic comparison shows that adding groups can hurt after recalibration. These counterexamples support an empirical contribution. They do not establish algorithmic originality or publication readiness. A confirmatory comparison should freeze the sensor configuration and thresholds before testing on new machines, collect independent normal samples per operating regime and assess both recall and false alarms with machine-level uncertainty.

## Reproduction

Use the two ZIP archives and environment in [Experiment 73](exp73.md) plus SciPy. Run `python experiments/exp74.py HYDRAULIC.zip ROBOT.zip` and `python experiments/exp74_check.py`. Add `--ai4i` to the check command to reproduce the [AI4I table](../results/exp74_ai4i.csv) from local Experiment 69 prediction archives. The archives and raw recordings are excluded. See [fold results](../results/exp74_folds.csv) and [per-seed totals](../results/exp74_summary.csv). Seed 0 denotes the chronological sensitivity only.
