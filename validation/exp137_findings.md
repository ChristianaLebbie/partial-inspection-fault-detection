# Experiment 137 | Keeping existing warnings under a false-alarm constraint

## Decision

Keep the original warnings and use a conservative threshold for additions as a research candidate. Reject the 80/20 split. No future-equipment certification is claimed. These are diagnostic alarms for the remaining-life endpoint of 30 cycles or less. Sensor fault flags are separate.

| 307-engine audit | False alarms with corruption | False alarms without corruption | Recovered with corruption | Lost with corruption |
|---|---:|---:|---:|---:|
| Original |0.380%|0.324%|0|0|
| 80/20 development allocation |0.322%|0.355%|156|933|
| Protected at nominal 1% |1.012%|1.420%|6276|0|
| Protected at nominal 0.5% |0.645%|0.818%|3291|0|

The 80/20 allocation raised the original threshold and lost positive decisions on 52 engines. The conservative alternative never cancels an original alarm. Among 28,416 positive corrupted replays, detections rose from 13,666 to 16,957. False alarms rose by 3,311 to 8,040 among 1,245,822 negatives. On unaltered replays 395 positives were recovered and 437 false alarms added (724 of 88,479 negatives). The candidate has 20 more total errors with corruption and 42 more without under equal error costs. No superiority at equal cost follows. Protecting original warnings does not recover all original misses.

## Protocol and limitations

Use the Experiment 136 environment and its six replay arrays. Run python experiments/exp136_prepare.py ../exp136_cache if absent, then python experiments/exp137.py ../exp136_cache and python experiments/exp137_check.py. No raw engine data are published here.

The same 71 engines fit the extra warning model as in Experiment 136. Its other 71 development engines have an original rate of 1.022% on corrupted negatives. Reallocating that budget risked losing warnings. A seeded split of the previously studied 707 official engines uses 400 for recalibration and 307 for audit. For each condition subtract original false alarms from the nominal allowance and use the stricter of the two residual score cutoffs. If original warnings already exceed the allowance, block additions and report infeasibility. Thresholds use only calibration scores. The conservative 0.5% target was added after inspecting the 1% audit result, so this comparison is exploratory. On the earlier 71 development engines the same conservative cutoff still exceeds 1% in both conditions. A change in population matters.

## Future risk and statistical scope

A separate probe sampled one negative inspection uniformly per engine across the simulated mixture. The buffered rule flagged 1 of 307. The one-sided exact 95% upper endpoint is 1.536% under independent representative sampling for a fixed rule. This diagnostic cannot certify 1%, particularly after adaptive selection.

The pooled analysis uses all 707 engines for calibration, leaving no independent test. Rank existing alarms above all candidates. The third largest sampled score is the cutoff, excluding ties. One sampled original alarm made the protected cutoff feasible. For a fixed score and independent identically distributed samples from a stable population, the probability of exceeding 1% is bounded by P(Binomial(707,0.01) <= 2) = 0.02757 for this order-statistic rule. If three or more sampled original alarms occur the procedure must return infeasible instead of cancelling alarms. This bound concerns a randomly selected negative inspection per engine under that mixture only. Historical reuse, population differences and post hoc choices prevent certification here. The pooled rates in exp137_pooled.csv are in-sample descriptions. See [Tong et al. on Neyman-Pearson calibration](https://yangfengstat.github.io/assets/pdf/tong2020neyman.pdf).

## Originality and the supervisor's question

[NASA sensor failure accommodation](https://ntrs.nasa.gov/api/citations/19920013267/downloads/19920013267.pdf) already uses models omitting a sensor and substitutes estimates. Order-statistic calibration also has prior art. The narrower research contribution is to quantify when a protected equipment alarm leaves enough room for sensor-informed corrections, explicitly reporting infeasibility and lost warnings. This study adds alarms on silent inspections. It does not prove that excluding the sensor itself is beneficial, that the method is first, or that it outperforms published systems. A prospective comparison should freeze the rule and compare keeping, excluding and replacing on the same fresh inspections at comparable alarm rates, tracking the first genuine warning for each engine.
