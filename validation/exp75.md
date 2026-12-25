# Experiment 75 | One false-alarm budget across visits and sensor choices

**Result.** In a retrospective SCANIA split, 34 of 6,401 trucks without recorded repair triggered at least one alarm under joint calibration (0.531%, one-sided exact 95% upper limit 0.707%). Even allowing every sensor group at every visit, only 7 of 664 repaired trucks triggered in the repair window (1.05%). This operating point is unsuitable as a stand-alone warning system.

## Population and experiment

Use the [SCANIA Component X training fleet](https://www.nature.com/articles/s41597-025-04802-6). A negative is a vehicle without recorded repair during its observed history. It may be censored or have an undiagnosed fault. Estimate the probability of at least one alarm during a comparable recorded history for a new negative truck. This is neither a lifetime guarantee nor a per-visit rate. Early alarms on eventually repaired trucks are outside the negative endpoint.

Randomly partition sorted vehicle IDs once with seed 75001. Fit on 9,420 trucks, reserve 7,065 for calibration (6,346 negatives) and 7,065 for evaluation (6,401 negatives, 664 repaired, 335,716 readouts). Earlier project experiments used this fleet. These partitions are disjoint within Experiment 75 only. Use a 12% random sample of fitting readouts (54,405, including 627 positive), three separate XGBoost classifiers using the fixed A/B/C groups in the existing loader, and all observed visits for calibration and testing. Count detection if any score crosses the cutoff from 24 time steps before repair through the repair time, inclusive. Thirteen repaired test trucks lack a window observation and count as misses. This endpoint does not prove advance notice. The trained scores use current observations only.

## Conditional population statement

For each negative calibration truck take M, the maximum score over every recorded visit and all three groups. With n = 6,346 such maxima choose the largest k with P(Binomial(n, 0.01) ≤ k) ≤ 0.05. Here k = 50. Set the cutoff to the 51st largest maximum (0.14493456) and require strict exceedance.

Conditional on fixed scoring functions and independent identically distributed negative truck histories, the probability over calibration draws that the population exceedance risk is greater than 1% is at most 0.047063. To see this, if the cutoff lies below the population 99th percentile, at most k observations reached that percentile. Each draw has probability at least 0.01 of reaching it. The binomial lower tail bounds that event. Strict exceedance is conservative with ties.

Any schedule selecting a subset of these same measurements can only remove threshold crossings. The bound therefore covers even adaptive choices among those fixed scores on the same visit path. It does not cover history-dependent rescoring, new sensors, visits caused by prior alerts, distribution shift or an indefinite horizon. Fleet or operator clustering could invalidate independence. The available data do not establish that assumption. Neither the threshold nor its guarantee transfers automatically to the robot and hydraulic samples in Experiment 74.

## Results on identical test trucks

The first four rows consider any crossing, as if all groups were available. The final two replay one group per visit with the same joint threshold. Random uses seed 75002. Time phase selects by floor(time step) modulo three.

| Calibration and scope | False-alarm trucks | Rate | Upper 95% | Repairs detected |
|---|---:|---:|---:|---:|
| Joint maximum |34|0.531%|0.707%|7|
| Bonferroni |21|0.328%|0.472%|6|
| Separate 1% calibration per group |141|2.203%|2.529%|18|
| Empirical 1% joint quantile |53|0.828%|1.040%|12|
| Joint, random |25|0.391%|0.545%|6|
| Joint, time phase |20|0.312%|0.454%|3|

The one-sided Clopper–Pearson limits are pointwise held-out checks, distinct from the calibration-draw bound. They are not simultaneous intervals for a post hoc winner. Bonferroni divides both risk and violation probability by three (k = 11 per group). Separate calibration allows 1% per group without division. The empirical comparator permits floor(0.01n) calibration exceedances with no confidence adjustment.

## Originality assessment

[Order-statistic Neyman–Pearson control](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) supplies the calibration principle. [Trajectory-level calibration](https://link.springer.com/chapter/10.1007/978-3-031-71162-6_20) already uses maxima over time. The subset argument is elementary. The targeted review does not support claiming a new statistical theorem.

The empirical contribution is a controlled comparison of sensor choice and repeated visits under one truck-level budget. Individually the separately calibrated groups raised alarms on 45, 53 and 56 of 6,401 negatives, each below 1%. Together they flagged 141. This directly shows why checking individual groups can misstate the operational risk. Joint calibration controls that risk under explicit assumptions but at very low recall. One extra detection over Bonferroni is insufficient evidence of superior utility. A stronger study would freeze the models, define a minimum acceptable recall and lead time before testing, and replicate on a different fleet with operator identifiers and a fixed follow-up horizon. Publication priority remains unverified.

## Reproduction

With the SCANIA training CSVs in data/scania and the project Python environment, run python experiments/exp75.py then python experiments/exp75_check.py. Only the checker requires no fleet records. It verifies all 24 [aggregate rows](../results/exp75_trucks.csv), ranks, denominators and exact confidence limits. No individual truck data or trained models are published.
