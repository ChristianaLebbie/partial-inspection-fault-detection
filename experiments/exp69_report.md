# Experiment 69 — first-alert retention and the remaining alarm budget

**Decision.** The new calibration rule preserved every first alarm, added true detections in all ten settings and improved mean yield over the fixed 0.90 score floor in all ten. Four yield gains cleared zero after adjustment. AI4I false-alarm uncertainty exceeded the limit, and the method did not consistently outperform fixed acquisition on engines. The full superiority criterion failed. Keep this as a development result.

## What was tested

[Protocol](exp69_protocol.md) · [Calibration mechanism and prior work](exp69_positioning.md) · [Secondary comparison](exp69_ablation.md)

A first alert ends inspection. For other cases the learned selector purchases one additional group. Its second threshold spends only the unused allowance from an empirical cap of 0.8 false alarms per 100 healthy calibration rows. The operational evaluation limit remains one per 100. A first alert can never be revoked. This protects previously detected visible faults but cannot recover every visible fault the first detector missed.

The AI4I analysis uses five new seeds under each schedule and five grouped outer folds, with the detector and policy fitted separately from calibration. The same 120 systems were used in previous development. C-MAPSS reuses Experiment 64 predictions for 707 test trajectories, with a positive target of at most 30 remaining cycles. No hidden/visible labels are inferred for engines. Neither arm represents an untouched confirmation cohort.

Efficiency counts extra true-positive records per 1,000 added sensor readings across first-negative cases. Multiple records may belong to the same machine. The floor rule requires a second score of at least 0.90 as well as exceeding the healthy 99.75th percentile. The union rule omits the floor. Both use the new run's learned choices and scores. Alternative selectors use the same residual calibration logic. The unmodified detector outputs in exp69_base files are intermediate diagnostics, not final policy results.

## Yield and false alarms

| Domain | Schedule | New rule | 0.90 floor | Log gain (AI4I) or fixed (engines) | Total false alarms per 100 healthy |
|---|---|---:|---:|---:|---:|
| AI4I | Random | 9.744 | 6.751 | 7.672 | 0.916 |
| AI4I | Rotating | 9.218 | 6.471 | 7.328 | 0.903 |
| FD001 | Random | 0.456 | 0.236 | 0.232 | 0.290 |
| FD001 | Rotating | 0.385 | 0.201 | 0.315 | 0.243 |
| FD002 | Random | 0.312 | 0.083 | 0.415 | 0.304 |
| FD002 | Rotating | 0.444 | 0.152 | 0.458 | 0.271 |
| FD003 | Random | 0.109 | 0.000 | 0.073 | 0.172 |
| FD003 | Rotating | 0.104 | 0.000 | 0.061 | 0.178 |
| FD004 | Random | 0.065 | 0.038 | 0.068 | 0.218 |
| FD004 | Rotating | 0.076 | 0.027 | 0.107 | 0.223 |

The 42 planned contrasts use simultaneous approximate 95% intervals from 2,000 matched system resamples within each domain, conditional on saved predictions. Sixteen passed. A favourable mean alone did not count as a pass.

- Hidden recall on AI4I rose from 58.81% to 75.98% under random acquisition and from 59.30% to 75.65% under rotation. Gains were +17.17 percentage points [12.03, 22.32] and +16.35 [11.19, 21.51].
- Visible recall rose from 82.74% to 85.85% and from 83.49% to 84.79%. No previously detected record was lost. The AI4I false-alarm upper bounds were 1.189 and 1.176, both above one. All eight engine upper bounds passed.
- Yield gains over the floor were supported on AI4I and FD002 in both schedules. Gains over the log-gain selector were +2.07 [1.19, 2.96] and +1.89 [0.94, 2.84] on AI4I. None of eight comparisons with fixed engine selection established superiority.
- No reduction in false alarms relative to union cleared zero. Under rotating AI4I, union achieved higher yield (9.557) than the candidate (9.218). No general preference over union is justified.

## What the calibration change contributed

The secondary check used the same number of allowed additional calibration alarms but ranked second scores across all healthy rows, including those already alerted. Excluding those rows lowered the cutoff on 49 of 58 splits. Across repeated AI4I seeds this recovered 96 more true-positive records and added 58 false alarms. Across both engine schedules it recovered 100 true-positive records and added 25 false alarms. These totals include repeated observations. They are not counts of distinct failures. The result quantifies a sensitivity and alarm trade-off. It does not establish novelty by itself.

## Reproduction and audit

Run python experiments/queue69.py on Windows or python experiments/exp69_acquire.py with schedule random or rotating and seeds 6900 through 6904. Use the source data described in Experiment 67 and Experiment 64 engine prediction files. Run exp69_score.py then exp69_audit.py from experiments with Python. The audit reconstructs calibration ranks by a separate selection calculation, rechecks first alerts, verifies AI4I folds and scores, and computes the secondary comparison. Run python experiments/exp69_check.py to check published arithmetic without local predictions. Recomputing intervals requires the prediction files.

[Means](../results/exp69_means.csv) · [Per-seed metrics](../results/exp69_metrics.csv) · [42 bounds](../results/exp69_paired.csv) · [Calibration ledger](../results/exp69_calibration.csv) · [Secondary comparison](../results/exp69_ablation.csv)
