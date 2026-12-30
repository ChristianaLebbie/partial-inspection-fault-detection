# Experiment 147 | Can an advisory preserve an urgent warning?

No tested setting met both criteria. The stricter calibration met the observed 1% urgent equipment false-alarm target in all 30 conditions. It moved 2,531 genuine urgent decisions into the advisory category. Keeping the information visible is different from preserving urgency.

| Operating rule | Conditions <=1% | Worst urgent rate | True warnings downgraded | First intact warnings downgraded | False alarms cleared | Net errors avoided |
|---|---:|---:|---:|---:|---:|---:|
| Preserve all original warnings |21/30|1.2355%|0|0|0|278|
| Protect correct calibration warnings |29/30|1.0533%|1,029|46|11,347|10,596|
| Calibrate to 0.9% |29/30|1.0544%|1,183|48|9,859|8,954|
| Calibrate to 0.8% |30/30|0.9677%|2,531|101|14,279|12,026|

The original alarm system is the reference for gains and losses. All four settings also include the same 339 recovered positives and 61 added false alarms from Experiment 139. Errors have equal weight for the net column. The 6,522 first warnings are first correct alerts per engine, schedule and target on unaltered histories. Under the 0.8% setting 148 true warnings were downgraded on unaltered readings and 2,383 under corruption. The unit is a repeated inspection decision, not a distinct engine failure.

## What the advisory tells us

The 0.8% setting generated 709,243 advisories. Of these, 341,694 occurred 31 to 45 cycles from failure, 99,529 occurred earlier and 268,020 were already within the urgent window. The last group includes 2,531 previously correct urgent warnings and 265,489 positive decisions that had no urgent alarm under the preservation rule. If advisories and warnings both trigger urgent action, zero of 30 conditions pass, with a worst false-alarm rate of 8.51%. Do not use the new category to claim universal warning protection.

At the common 0.9% calibration target the augmented regression in Experiment 146 and the two-horizon model both passed 29 conditions. The new model lost 1,183 rather than 2,404 positive decisions but cleared 9,859 rather than 10,846 false alarms. These are different operating points. This is a descriptive comparison, not proof of superiority.

## Design and limitations

Three groups of engine histories fit two classifiers for remaining life of at most 30 and at most 45 cycles. The training data also include 305 FD002 and FD004 source engines. Both models use the Experiment 146 past and current companion features without sensors 7 and 12. Sort their two outputs at each visit to enforce nested horizons. The smaller score determines confirmation of original urgent calls. The larger score at or above 0.5 triggers an advisory when no urgent warning remains. Every downgraded original warning remains an advisory regardless of score. Other visits are routine. Neither the scores nor the 31–45 cycle band constitute observed physical degradation labels.

Rotate five engine folds. Use the original three schedules for fitting and a fourth engine group for calibration. The remaining engine group supplies evaluation outcomes across 15 schedules with and without injected sensor errors. The calibration guard takes the lowest urgent score among correct original warnings on calibration engines. Budget rules take the strictest cutoff across calibration schedules and sensor conditions, accounting for the fixed additions. No evaluation thresholds are refitted. The same 218 PHM08 engines and prior analysis of the 31–45 band make these exploratory results. The observed rates do not certify a future population.

## Originality assessment

[A Multi-Class Predictive Maintenance Framework for Jet Engines Using the C-MAPSS Dataset](https://www.mdpi.com/2075-1702/14/6/695) already uses three remaining-life-based health states. The three labels alone do not establish novelty. A candidate contribution is to audit when a sensor-driven downgrade hides the first true warning under partial inspection, separately reporting the operational burden of advisories. This work does not establish literature priority or reproduce the cited method.

## Reproduction

Use the original files and five caches from Experiment 146. Schedule index j follows Experiments 138, 139, 140, 142 and 144, three draws each. In the CSV, watch means advisory and near means 31–45 cycles.

    python experiments/exp147.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new
    python experiments/exp147_check.py

Checks reconcile all decisions and first-warning denominators with Experiment 146 and enforce disjoint routine, advisory and urgent counts.
