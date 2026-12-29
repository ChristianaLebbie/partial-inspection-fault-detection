# Experiment 134 | Preserving equipment warnings under partial inspection

## Findings
The guard keeps a warning whenever the original model or the learned exclusion policy warns. It cannot suppress an original warning at fixed thresholds. Across 2,956,086 simulated corruptions the guard recovered 1,198 positive decisions and added 552 false alarms relative to the original. Of 72,714 positive decisions, 39,494 were still missed. Preserving existing warnings does not prevent misses that were already present.

| Policy | Recovered | Newly missed | False alarms added | False alarms cleared | Net errors avoided | Diagnostic false-alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| Original |0|0|0|0|0|0.283%|
| Learned exclusion |1198|0|552|6|652|0.302%|
| Guarded exclusion |1198|0|552|0|646|0.302%|
| Either original or excluded model |1248|0|610|0|638|0.304%|

Net counts give the same weight to both errors. The guard gave up six false-alarm corrections and prevented no additional misses here. Versus either warning it gained eight net decisions but detected 50 fewer positives. This is descriptive evidence only. On 209,765 unaltered decisions the guard recovered 78 positives and added 42 false alarms. The learned policy did the same.

## Transfer design
The 425 fit and 142 development engines from Experiment 132 were used for training and thresholds. Its 142 evaluation engines were set aside. Evaluation used the four official truncated C-MAPSS test sets (100, 259, 100, 248 engines). None matched a training-file engine on the first ten cycles of settings and readings. These are separate engines for the safeguard study. Earlier project work used these benchmark files for other questions, so this is not a completely unseen external dataset. Of 707 engines, 159 reached the remaining-life window of 30 cycles or fewer. Ending life offsets came from the supplied RUL files.

Three inspection schedules and two target sensors (m7 and m12) generated repeated observations per engine. Bias, linear drift and intermittent shifts of both signs used 1, 2 and 4 operating-condition standard deviations. Drift ramps restart within remaining-life bands and reach the assigned amplitude at the final observed reading of each band. Intermittent results count active pulses. These simulated scenarios are not estimates of real sensor fault prevalence. Repeated decisions are dependent. No inspection priority or test-set tuning was used.

## Sensor discrepancy check
The instantaneous check keeps its development-set 99th percentile cutoff. The additional channel flags the absolute signed mean over up to four readings above its own 99.9th percentile. Both thresholds use unaltered development readings. This union preserves every instant detection by construction. Sensor flags are evaluated separately from equipment diagnosis. They do not trigger automatic suppression. The joint detector has no 1% false-flag guarantee.


The reference uses the Experiment 133 score (the larger of absolute residual and twice the absolute four-reading mean), recalibrated on the full development pool at its 99th percentile. The exploratory union accepts either the instantaneous flag or that reference flag. This last comparison was added after evaluation and needs new validation. No detector thresholds were selected on test engines.

| Sensor outcome | Instant | Additional channel with instant | Reference 133 | Exploratory union |
|---|---:|---:|---:|---:|
| Unaltered false flags | 1.043% | 1.096% | 1.148% | 1.784% |
| bias 1 SD | 9.018% | 10.224% | 32.202% | 34.226% |
| drift 1 SD | 3.439% | 3.654% | 7.360% | 8.821% |
| intermittent 1 SD | 9.047% | 9.261% | 8.703% | 13.668% |
| bias 2 SD | 62.531% | 74.332% | 94.929% | 96.440% |
| drift 2 SD | 18.822% | 21.714% | 39.468% | 41.326% |
| intermittent 2 SD | 62.545% | 63.739% | 53.856% | 72.529% |
| bias 4 SD | 99.788% | 99.945% | 99.950% | 99.978% |
| drift 4 SD | 56.859% | 59.386% | 68.321% | 69.815% |
| intermittent 4 SD | 99.789% | 99.819% | 99.591% | 99.890% |

The exploratory union protects both sets of detections at the expense of more false flags. These operating points are not matched for false flags. No claim of statistical superiority or industrial readiness follows.

## Reproduction
Run python experiments/exp134.py then python experiments/exp134_check.py from the repository root with the Experiment 131 environment. Supply train_FD001 through train_FD004 text files in data/cmapss and the corresponding test and RUL text files in data/exp64_external. In results/exp134_policy.csv tp and fp are original counts before changes. In results/exp134_detector.csv panel_seed is the schedule seed pooled over panels. Only aggregate counts are distributed.
