# Experiment 62 results

**Decision.** Do not replace plain stacking with the age interaction. Neither inspection schedule met the joint targets. This is a development study on 120 AI4I-PMDI systems with 10 repeated seeds, two schedules and five outer folds per run. All 20 runs were checked against local predictions, fold assignments and cutoffs. The history perturbation tests also passed.

| Schedule | Method | Average precision | Hidden recall | Visible recall | False alarms per 100 healthy |
|---|---|---:|---:|---:|---:|
| Random | Current | .42344 | 22.04% | 75.94% | 1.099 |
| Random | Stack | .55916 | 41.19% | 68.99% | 1.026 |
| Random | Age interaction | .55310 | 41.05% | 68.21% | 1.030 |
| Rotating | Current | .43465 | 21.03% | 76.05% | 1.179 |
| Rotating | Stack | .57488 | 42.81% | 70.41% | 1.054 |
| Rotating | Age interaction | .56730 | 43.08% | 69.43% | 1.082 |

## Did the interaction help?

Hidden recall differences from stacking were −0.14 percentage points under random inspection (simultaneous 95% interval −1.62 to +1.33) and +0.27 under rotation (−0.82 to +1.35). Neither rules out zero. Differences from fixed history were −1.01 and −1.48 points. Visible recall fell 7.73 and 6.62 points relative to current readings, exceeding the one-point allowance. Both mean false-alarm rates exceeded one, although their intervals include one. These paired intervals condition on the fitted models.

## Following the same record across schedules

When rotation revealed a previously hidden fault, the age model added 253 alarms and lost 23 across 771 record-seed pairs, a net +29.83 points. When rotation obscured a visible fault, it added 41 and lost 226 across 690 pairs, a net −26.81 points. For faults with unchanged control, net changes were +1.11 points for hidden and −0.57 for visible. Plain stacking showed the same directional pattern. Changing schedules also changes histories, calibration and fitted models. These repeated observations are descriptive and do not identify causal effects.

## Research decision

Test the value of acquiring one additional sensor group before changing the score again. Compare a decision based only on currently available information with a random second check and a training-selected fixed second check at identical measurement cost. Freeze the acquisition budget and calibration procedure before evaluation. Report incremental faults recovered per additional measurement, alarms on healthy cases and visible faults lost, using visibility under the original inspection for every comparator. The complete AI4I values allow simulation, but field value and originality require separate evaluation. This proposal has not been tested.

See [protocol](exp62_protocol.md), [prior work](exp62_prior_work.md), [all ten methods](../results/exp62_means.csv), [paired intervals](../results/exp62_paired.csv), [age breakdown](../results/exp62_changes.csv) and [schedule audit](../results/exp62_switches.csv). Run exp62_switches.py after the main verification step for the exploratory schedule audit.
