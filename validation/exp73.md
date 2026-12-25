# Experiment 73 | Accumulator sensing and an external robot replay

**Recommendation.** Keep the one-pressure-channel result as the strongest low-alarm candidate for fresh validation. Separate the measurement design from the stopping rule. The first improves detection here. The second reproduces a specific three-group classifier with fewer acquisitions, including its mistakes.

## Accumulator

[UCI hydraulic systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) supplies one test rig. Positive means accumulator pressure below 130 bar. Use the original chronological boundaries with 1,323 fitting cycles, 441 calibration cycles and 441 evaluation cycles. The fitting block contains cooler settings 3 and 20, the test block only 100. The calibration block spans 20 and 100. Settings are diagnostic metadata and never predictors. The test period was previously examined, including during feature design. This is exploratory.

The original first-stage readings averaged out rapid changes. Compare a cycle mean, a six-step transient representation (local level, spectral energy and changes), and the first second of the cycle at 100 Hz (subtract first sample and include first differences). Use PS1, PS2 and EPS1, in that order. Each channel has its own Extra Trees classifier. The three-channel sum uses equal weights. Each fixed model sets its own strict threshold on calibration negatives allowing floor(0.008 × negative count) false alarms. There are only 100 calibration negatives, so the cutoff is the largest negative score.

| Features and policy | TP / 408 | FP / 33 | Acquired channels | Recall |
|---|---:|---:|---:|---:|
| Cycle means, full |4|0|1323|1.0%|
| Six-step transient, full |35|0|1323|8.6%|
| First second, PS1 |235|0|441|57.6%|
| First second, PS1 and PS2 |163|0|882|40.0%|
| First second, full |240|1|1323|58.8%|
| First second, protected order 0 |240|1|1246|58.8%|

PS1 alone detected 74/142 at 90 bar, 132/133 at 100 bar and 29/133 at 115 bar. The full model detected 81, 126 and 33 respectively. Full versus single is a net gain of five with different cases. One error in 33 negatives is 3.03 per 100. Even zero in 33 gives a one-sided 95% binomial upper limit around 8.7% assuming independence. Repeated cycles may be correlated. No 1% population guarantee follows. Experiment 72 used different acquisition groups and training sizes, so use the matched controls above for attribution.

**Secondary test.** Withhold each entire valve setting, calibrate on the next sorted setting cyclically and fit on the other two. Pool each cycle once. PS1 first-second detection reached 1,291/1,606 with 12/599 false positives. Full first-second detection reached 899/1,606 with 6/599 false positives, slightly above 1%. This tests alternative operating splits within one rig. It cannot validate transfer to another hydraulic machine.

## Independent equipment source

[UCI Robot Execution Failures](https://archive.ics.uci.edu/dataset/138/robot+execution+failures) provides force and torque traces after an event. Use the normal label against other outcomes. This is retrospective classification, not forecasting. The independent dataset tests the same acquisition algorithm with refitted models. No hydraulic classifier is transferred. Robot tasks are not independent operators.

Among 463 traces, LP2 and LP3 share all 46 unique traces. LP5 overlaps 45 unique traces with LP2 and 116 with LP4. Exclude LP3 and LP5. The three remaining task pools have no identical traces across them. Fit/calibrate/test rotations are LP4/LP2/LP1, LP1/LP4/LP2 and LP2/LP1/LP4. One acquisition represents force and torque along one axis. Use mean, standard deviation, extrema and standard deviation of differences. The externally tested policy uses X, Y, Z order. Repeated traces inside a task count as recorded events in this primary comparison.

| Test task | Full and protected TP | FP | Acquisitions, full to protected |
|---|---:|---:|---:|
|LP1|37/67|0/21|264 to 202|
|LP2|27/27|19/20|141 to 94|
|LP4|93/93|24/24|351 to 194|

Identical decisions demonstrate fidelity. LP2 and LP4 failed alarm control. Even after deduplicating within each task and using four stratified folds with two for fitting, one for calibration and one for evaluation, false positives were 4/21, 3/20 and 5/24 respectively. The small normal samples and poor transfer preclude operational use. The [two-site protocol](review_57_69/protocol.md) still requires distinct machines and adjudicated fault visibility.

## Exact decision check and novelty

Round each channel probability to an integer from 0 to 1,000 in the reference and stopped model alike. If the running sum exceeds the cutoff, the final answer must be positive. If the running sum plus 1,000 per remaining channel cannot exceed it, the final answer must be negative. Otherwise acquire the next group. The proof follows from nonnegative bounded scores and exact integer addition. This protects every reference detection on any subset, including visible faults. It does not guarantee that those faults were detected initially or that a cheaper single sensor would agree.

All three cyclic orders reproduced every reference flag in 26 comparisons each. The script computes complete scores offline to audit equality. Counts simulate acquisition, not measured wall-clock savings. The AP column for stopped policies is the full reference ranking for auditing. Early exits supply a binary decision only. There is no claim of preserving the exact continuous score.

[Published work on residual-capacity certificates](https://www.mdpi.com/2227-7390/14/13/2343) already describes lossless stopping of additive ensembles. [Costly feature acquisition](https://arxiv.org/abs/1711.07364) and [hydraulic feature extraction](https://www.mdpi.com/1424-8220/22/7/2479) also have prior art. The narrower empirical contribution is testing separate acquired physical groups, comparing to one- and two-group controls, and showing that exact alarm fidelity and lower cost can coexist with poor transfer of the alarm threshold. The evidence does not justify claiming the stopping rule as new. An independent pressure-rig replication and a comparison at matched false-alarm rates are necessary before claiming broader benefits.

## Reproduction

Use Python 3.11, NumPy, pandas and scikit-learn. Download the original [hydraulic](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip) and [robot](https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip) ZIP archives separately. From the project root run `python experiments/exp73.py HYDRAULIC.zip ROBOT.zip` followed by `python experiments/exp73_check.py`. Source hashes are checked. See [156 results](../results/exp73_results.csv) and [summary](../results/exp73_summary.csv). Robot severity columns are inapplicable and coded as zero. No raw recordings are included.
