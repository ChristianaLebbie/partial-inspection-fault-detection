# Experiment 142 | Does a higher threshold for removing warnings help?

**Recommendation:** keep the simple protected rule as the safety comparator. The asymmetric rule offered no additional benefit over it on the new schedules. No tested rule preserved all genuine warnings and kept equipment false alarms at or below 1% in all conditions.

## Principal test

Three new inspection schedules with new simulated intermittent pulses on 218 previously studied PHM08 engines. Each schedule was evaluated with and without simulated sensor faults. A positive means at most 30 remaining cycles. The unit is an inspection decision repeated across schedules and simulated faults, not an independent failure. Changes are relative to keeping the observed reading.

| Rule | Positive decisions recovered | Newly missed | Added false alarms | Cleared false alarms | Conditions at most 1% | Worst rate |
|---|---:|---:|---:|---:|---:|---:|
| Retain |0|0|0|0|4/6|1.233%|
| Symmetric |1034|1017|555|1521|4/6|1.148%|
| Asymmetric |1034|0|555|0|4/6|1.280%|
| Never withdraw |1034|0|555|0|4/6|1.280%|
| Budget |1034|2730|555|2476|5/6|1.060%|

With equal costs, asymmetric switching made 479 fewer errors than retention (95% paired interval 228 to 716) but 504 more than symmetric switching (137 to 884 more). It matched never withdrawing because no original positive decision passed the withdrawal test. The symmetric rule removed 1,521 false alarms but lost 1,017 true warnings, 207 of which also warned correctly before corruption. Asymmetry becomes preferable to symmetry on these counts when one miss costs more than 1,521/1,017 or about 1.50 false alarms. This is a break-even calculation, not an estimate of real costs. Intervals resample whole engines 10,000 times, hold fitted models fixed and are not multiplicity-adjusted.

## Secondary checks

Across all 12 schedules and two conditions each, the asymmetric rule met 1% in 16/24, with 4,302 recoveries, no losses, 2,370 added false alarms and one cleared. Retention met 17/24. The budget rule met 23/24 but suppressed 9,750 true decisions including six first warnings on unaltered histories. It is unsuitable as a warning-preserving rule. The 0.9% training allowance was infeasible in eight of 30 calibration strata. In such folds the budget variant permitted every eligible withdrawal, even though this could not guarantee compliance.

## Method

Five folds split whole engines. For each test fold the next fold calibrates the budget rule. Three remaining folds train a boosted classifier using original schedules only. It scores whether excluding a sensor corrects the equipment decision when the frozen Experiment 135 detector flags the reading and exclusion changes the decision. Inputs include both diagnostic margins, replacement margin, detector score, absolute discrepancy, previous exclusion score, companion coverage, target reading gap and sensor identity. No priority, true remaining life or injected-error label enters the score. All learned rules add a warning above 0.5. Symmetry withdraws above 0.5, asymmetry above 0.9. Outputs are scores, not verified probabilities. New schedules do not constitute an independent fleet.

## Contribution and prior work

[Industrial alarm research](https://www.sciencedirect.com/science/article/pii/S0959152411001296) already considers delay, false alarms and misses. [Aircraft engine diagnostics](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20030067984.pdf) addresses simultaneous component and sensor faults. Our within-inspection comparison differs from temporal alarm resetting. Experiment 141 quantified the difference between adding and withdrawing a warning. Experiment 142 tests the idea directly and finds no improvement over a simpler no-withdrawal comparator on new schedules. The direction-specific evidence is useful for a paper, but threshold asymmetry alone is not established as a new or superior method. The published systems were not reimplemented.

## Reproduction

Use the earlier replay arrays for 138–140 and the recorded detector thresholds. The optional cache directory for new schedules must not exist before preparation. Run from the project root.

    python experiments/exp142_prepare.py ../exp142_new
    python experiments/exp142.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new
    python experiments/exp142_check.py
