# Experiment 64 — protecting visible faults under a shared alarm budget

**Decision.** The proposed rule passed all ten planned criteria on AI4I-PMDI. The engine transfer check did not establish consistent superiority. The primary claim is confined to the tested partial-inspection simulation.

## AI4I-PMDI

We reserved part of the alarm budget for high-confidence first inspections. The second score can trigger another alarm under a stricter cutoff. Calibration uses healthy records on systems held apart from fitting and testing. Comparator and candidate thresholds are specified in the [development protocol](exp64_protocol.md). We used 120 systems, two schedules, ten seeds per schedule and five grouped outer folds. All 20 runs were checked against saved decisions and scores. Repetition changes assignments and schedules, without adding machines.

| Schedule | Hidden recall, adaptive | Hidden recall, fixed | Visible recall, adaptive | Visible recall, first only | Adaptive false alarms per 100 healthy |
|---|---:|---:|---:|---:|---:|
| Random | 75.88% | 60.85% | 83.81% | 81.70% | 0.695 |
| Rotating | 75.45% | 62.06% | 84.77% | 83.52% | 0.680 |

The table below gives simultaneous approximate 95% intervals from 2,000 paired system resamples, conditional on saved predictions. Recall differences are in percentage points.

| Criterion | Random | Rotating |
|---|---:|---:|
| Hidden gain over training-selected fixed | +15.03 [7.43, 22.64] | +13.39 [5.72, 21.06] |
| Hidden gain over uniform | +21.68 [16.05, 27.31] | +19.79 [13.94, 25.65] |
| Hidden gain over identical purchases redistributed | +27.12 [19.51, 34.72] | +26.99 [18.93, 35.06] |
| Visible change versus first only | +2.11 [0.33, 3.88] | +1.25 [−0.55, 3.06] |
| False alarms per 100 healthy | 0.695 [0.507, 0.884] | 0.680 [0.513, 0.846] |

Both visible lower bounds exceed the −1 point margin. This is a population-level safeguard under these resamples. Relative to the original first detector, the rule lost 12 visible detections and recovered 34 over 1,069 random record-seed observations, and lost 13 and recovered 27 over 1,099 rotating observations. Counts include repeated records. The added first-stage protection raised visible recall from 79.04% to 83.81% and from 79.20% to 84.77% compared with the strict second-stage cutoff alone on identical scores. It also raised false alarms from 0.311 and 0.316.

Experiment 63 achieved higher hidden recall (82.44% and 81.02%) with different seeds and thresholds. It failed the visible safeguard. The difference between experiments is descriptive. The PR_AUC column records average precision of each stage score, not the joint alarm.

## Secondary checks on the acquisition decision

In [18 exploratory comparisons](../results/exp64_secondary.csv) with separate simultaneous intervals, the adaptive policy improved hidden recall over all eight deterministic mappings from initial to follow-up group under both schedules. The best fixed mapping, CAA, orders C after A and A after B or C. The gains were 7.04 points [1.21, 12.87] and 7.65 [2.38, 12.93]. CAA acquired about 2.33 new readings per case versus 1.40 for adaptive selection. Removing history from the router lowered hidden recall by 5.94 points [2.84, 9.03] and 5.05 [1.55, 8.55]. Sensor counts differ for these comparisons. Only the redistributed comparator holds the entire purchase mix constant.

## External benchmark

We obtained separate test trajectories from the [C-MAPSS mirror](https://github.com/SumantMalekar/CMAPSSData). All four mirrored training matrices matched the local training files numerically. There were 707 test trajectories and 104,897 test cycles. Of these, 159 trajectories contained at least one cycle within 30 cycles of failure. We evaluated both schedules on the same trajectories. The [engine protocol](exp64_external_protocol.md) was committed before evaluating test outcomes.

The engine task requires refitting. No ground-truth revealing sensor labels exist here. The router instead learned which single group scored highest on positive training rows using grouped out-of-fold predictions. The detector used 120 trees for each engine model, without AI4I physical proxies. The result tests transfer of the procedure, not a frozen model or the hidden/visible safeguard. One schedule draw per setting and few positive engines limit precision.

| Domain | Random recall, adaptive / fixed | Rotating recall, adaptive / fixed |
|---|---:|---:|
| FD001 | 50.90% / 45.48% | 46.08% / 42.77% |
| FD002 | 28.15% / 29.35% | 31.00% / 29.44% |
| FD003 | 47.08% / 45.02% | 47.08% / 46.74% |
| FD004 | 13.08% / 12.85% | 12.04% / 12.04% |

All eight false-alarm upper bounds were below one per 100. Only two of 24 simultaneous recall contrasts cleared zero, both for rotating FD002 against uniform and matched selection. None cleared zero against fixed. First-only recall exceeded adaptive recall in both schedules on FD003 and FD004. The symmetric intervals can extend below zero for near-zero false-alarm rates. Only the upper bound enters the decision.

In an exploratory scoring check, second-stage average precision exceeded fixed in eight settings with two simultaneous intervals above zero. Using a single second-stage cutoff at the 99.3rd healthy percentile improved adaptive recall relative to the split rule in all eight settings. This is diagnostic evidence of threshold sensitivity, not a reason to replace the planned endpoint. Test outcomes have now been inspected. Further tuning requires fresh validation.

[Primary results](../results/exp64_paired.csv) · [Engine results](../results/exp64_external_metrics.csv) · [Engine intervals](../results/exp64_external_bounds.csv) · [Ranking diagnostics](../results/exp64_engine_ranking.csv) · [Novelty review](exp64_novelty.md)

## Reproduction

From the repository root with project dependencies and the original AI4I files in data, run the following in order. The queue wrappers are for Windows and check available memory. On other platforms run exp64_acquire.py and exp64_controls.py individually with schedule (random or rotating) and seed (6400 through 6409). The secondary controls depend on the primary predictions.

1. Run python experiments/queue64.py and python experiments/exp64_verify.py.
2. Run python experiments/queue64_controls.py and python experiments/exp64_compare.py.
3. Place the twelve mirror text files for train, test and RUL under data/exp64_external. Check [file hashes](../results/exp64_external_sha256.txt). The original train files should remain under data/cmapss. Run python experiments/queue64_external.py or run exp64_external.py with each of FD001 through FD004. Then run python experiments/exp64_external_verify.py.
4. Run python experiments/exp64_diagnostics.py followed by python experiments/exp64_ranking.py. Diagnostics are retrospective. Raw input files, logs and record-level predictions remain local.
