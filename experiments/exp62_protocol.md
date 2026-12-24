# Experiment 62 development run

AI4I only, seeds 6200–6209, random and rotating inspection with schedule seed 100 + seed. These are repeated measurements of the same systems. No independent confirmation is claimed. The design is in exp62_design.md. This implementation note was written after the first runs began.

Run python experiments/queue62.py on Windows or python experiments/exp62_age.py random 6200 for an individual run. Replace random with rotating for the other schedule. Use python experiments/exp62_verify.py after training. Reproduction requires the AI4I and AI4I-PMDI files expected by src/pfi/data.py. Machine predictions stay local.

Five grouped outer folds. Reserve one of four grouped partitions of the outer training data for calibration. Fit the three experts on the remaining systems and train logistic combiners on four-fold grouped out-of-fold predictions there. Use the 99th percentile (higher order statistic) of each method's healthy calibration scores and strictly exceed it for an alarm. No test-time visibility labels. The mixture and protected comparators use their previous training selection rules with the same new calibration split. Historical scores from other experiments are not matched controls here.

The primary candidate interacts history-minus-current log odds with log(1 + inspections since previous reading) and unseen indicators for currently missing sensors. Controls include main effects only, permuting age features separately within training and target inputs, plain stacking, fixed air/process/wear history and its stack. The shuffled control is a diagnostic only.

Report percentage-point differences in hidden recall against stacking and fixed history, visible recall against current and false alarms per 100 healthy rows. Also compare against fixed stacking. Simultaneous approximate 95% intervals use the maximum absolute standardized deviation across all ten contrasts, 2,000 paired system bootstrap draws shared across schedules and seeds, conditional on predictions. Summaries of alarm changes use the oldest missing sensor, with never-observed sensors separated. Added healthy alarms are errors.

Elapsed time and masks already appear in [GRU-D](https://doi.org/10.1038/s41598-018-24271-9). The research question is whether disagreement conditioned on reading age recovers more hidden faults without losing visible faults or exceeding the false-alarm budget. The age feature alone cannot establish novelty.
