# Experiment 140 | Calibrating equipment warnings across inspection schedules

No tested method satisfied both constraints. The existing alarm rate exceeds 1% in five conditions. Keeping every warning necessarily retains those false alarms. Selective withdrawal could preserve genuine cases in principle, but the tested scores could not separate them perfectly.

## Design

The 218 complete PHM08 engines were partitioned into five folds. Each fold uses thresholds set on the other four folds from the original schedule set only. The strictest cutoff across clean and perturbed conditions and three original schedules is applied to held-out engines in all three schedule sets. Only the third set uses newly drawn inspection and pulse patterns. Schedules share engines and are not independent populations. Positive means 0 to 30 remaining cycles. Observations repeat engines and injected scenarios.

All methods except original retain the three-visit additions of Experiment 139. Raise raw applies a higher cutoff to all original positives. Raw protects original warnings supported by either alternative and ranks other warnings by raw margin. Peer adds reliability weighting toward the mean alternative margin. Detector weights are classifier scores transformed by the logistic function, not certified probabilities. Two exploratory variants added after initial scoring allow withdrawal only on flagged readings. Narrow uses a 0.8% calibration target and narrow_full uses 1%. If protected decisions alone exhaust the allowance, no optional positives are kept. This fallback occurred in four of five folds for narrow and two for peer. Meeting the 1% audit target does not imply that the 0.8% calibration objective was feasible.

## Equipment warning trade-off

| Method | Conditions at or below 1% | Worst rate | Positive decisions recovered | Positive decisions lost | First warnings lost on intact trajectories |
|---|---:|---:|---:|---:|---:|
| Original |13/18|1.130%|0|0|0|
| Guard |13/18|1.135%|213|0|0|
| Raise raw |18/18|0.869%|213|18163|740|
| Raw |18/18|0.898%|213|10978|166|
| Peer |18/18|0.899%|213|10796|121|
| Narrow |18/18|0.918%|213|8343|4|
| Narrow full |16/18|1.061%|213|2871|1|

First warnings are the earliest original positive alerts within the diagnostic window for each engine, schedule and sensor on unaltered histories. Four of 3,911 were suppressed by narrow. Of its 8,343 lost true decisions, 1,057 were also correct before perturbation, including four on intact histories. It cleared 7,332 false alarms but introduced 31. By contrast the guard recovered 213 positives and added 31 false alarms without losses. Prefer the guard as the warning-preservation reference. Do not claim a 1% guarantee or recommend automatic withdrawal.

## Interpretation and originality

[Aircraft engine fault diagnosis using multiple filters](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20030067984.pdf) already considers sensor errors and component degradation jointly. This work quantifies the cost of suppressing a warning under incomplete inspection, including the first correct warning, separately from sensor anomaly detection. The narrower rule is exploratory. The comparison establishes neither publication priority nor statistically independent superiority. No test-conditioned retuning should be described as external validation.

## Reproduction

Use the Experiment 138 and 139 complete caches and Experiment 135 thresholds. The three schedule groups are complete (138), new_schedule (139) and fresh_schedule (140). Each seed denotes a different draw in each group. No RUL or injection labels are used for decisions.

    python experiments/exp140_prepare.py ../exp140_new
    python experiments/exp140.py ../exp138_cache ../exp139_new ../exp140_new
    python experiments/exp140_check.py
