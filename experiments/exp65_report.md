# Experiment 65 — evidence for choosing the next sensor

**Decision.** The method more often selected the group that reveals the fault on AI4I. That advantage did not consistently translate into higher detection across methods or datasets. Keep claims of general superiority and independent confirmation open.

## A. Comparisons on AI4I-PMDI

Five seeds under each of two schedules, 50 grouped outer folds and 120 reused systems. All ten runs were verified from saved predictions. The adaptive router learns from diagnostic mode annotations. The competing policies learn from binary fault labels. All see the same policy inputs, use the same detectors, make one follow-up visit and apply the same [alarm budget](exp64_protocol.md). The number of additional readings varies with the chosen group.

We adapted the squared-error regression on observed loss reduction in [Gadgil, Covert and Lee, ICLR 2024, equations 2–3](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) to grouped sensors and cross-fitted gradient-boosted trees. The regressions estimate log-loss reduction, also evaluated per additional reading. Brier loss is a sensitivity comparison. This tests published acquisition principles, not a reproduction of the original neural implementation. History is used to choose a group but excluded from the final detector. Estimated loss reduction need not equal true conditional mutual information in this setting. Training annotations give the proposed router extra supervision.

| Schedule | Selection rule | Hidden recall % | Visible recall % | False alarms per 100 | Added readings | Revealing group acquired % |
|---|---|---:|---:|---:|---:|---:|
| Random | Diagnostic router | 77.03 | 86.42 | 0.669 | 1.429 | 95.47 |
| Random | Log gain | 75.13 | 86.98 | 0.698 | 1.785 | 78.58 |
| Random | Log gain per reading | 71.97 | 86.80 | 0.649 | 1.481 | 81.44 |
| Random | Brier gain | 75.49 | 87.35 | 0.676 | 1.795 | 79.31 |
| Rotating | Diagnostic router | 76.27 | 82.92 | 0.628 | 1.408 | 95.83 |
| Rotating | Log gain | 74.01 | 82.67 | 0.622 | 1.730 | 78.22 |
| Rotating | Log gain per reading | 71.54 | 83.30 | 0.598 | 1.433 | 81.90 |
| Rotating | Brier gain | 74.50 | 82.67 | 0.607 | 1.764 | 76.93 |

Six of ten planned bounds passed. Paired 95% intervals use 2,000 system resamples shared across seeds and schedules, adjusted over the ten comparisons and conditional on saved predictions. The hidden-recall gain over log gain was +1.90 percentage points [−0.36, 4.16] for random and +2.26 [0.12, 4.40] for rotating. Both gains over the per-reading variant cleared zero. Neither gain over Brier did. Both false-alarm upper bounds were below one. The visible change versus the first-only detector was +0.44 [−2.08, 2.95] for random and +3.16 [0.43, 5.90] for rotating. The random lower bound misses the minus-one-point margin. The earlier ten-of-ten result in Experiment 64 used different seeds and comparators. The safeguard has not replicated on both schedules.

An exploratory analysis with its own 12 simultaneous bounds found 0.356 [0.289, 0.423] and 0.321 [0.259, 0.383] fewer readings per case than log gain. The revealing group was acquired 16.90 [10.66, 23.14] and 17.61 [11.43, 23.79] points more often on initially hidden faults. Reductions in readings versus the per-reading rule remain uncertain. Identifying the revealing group is a training target, not proof that the detector will recognize a fault.

## B. Operating-condition calibration

We reused the 707 test trajectories and prediction scores from Experiment 64. Healthy calibration rows were reconstructed from the training engine IDs and remaining-life rule. Separate thresholds used rounded operating settings, falling back to pooled cutoffs below 500 healthy calibration rows. The two single-regime domains FD001 and FD003 produced identical decisions. Across the four multi-regime settings, recall changed as follows.

| Domain | Schedule | Pooled recall % | Regime recall % |
|---|---|---:|---:|
| FD002 | Random | 28.15 | 31.00 |
| FD002 | Rotating | 31.00 | 32.11 |
| FD004 | Random | 13.08 | 14.70 |
| FD004 | Rotating | 12.04 | 11.34 |

Only FD002 random had a simultaneous lower bound above zero (+2.85 points [0.30, 5.40]). All eight false-alarm bounds passed. Do not replace pooled calibration across all domains. These test trajectories had been examined previously.

## C. Separate sensor-defect benchmark

[Ehlenbröker et al., Typical Sensor Defects Dataset](https://doi.org/10.5281/zenodo.56358) provides variants of a common temperature recording. We verified the archive against the repository checksum and checked which readings changed. Sensor 2 is the affected channel. Its position was randomized per 50-second episode. A fault is visible if the first reading included the changed channel. Only earlier first readings enter history. The [protocol](exp65_protocol.md) separates fitting, calibration and evaluation chronologically and changes defect severity. The clean counterpart defines the label and is never a simultaneous predictor. This is a refitted temperature-specific simulation on one recording, not independent machines.

| Schedule | Defect | Hidden recall, adaptive % | Visible recall % | False alarms per 100 healthy |
|---|---|---:|---:|---:|
| Random | Offset / drift | 84.20 | 100 | 0 |
| Random | Noise | 53.02 | 96.37 | 0 |
| Rotating | Offset / drift | 88.17 | 100 | 16.96 |
| Rotating | Noise | 60.62 | 97.77 | 16.96 |

Mean hidden recall exceeded the fixed and uniform rules in all six cells. Rotating inspection failed the alarm budget in all three. False alarms can inflate apparent recall. Clean records and unchanged channels recur across defect variants. The random first-only detector also missed every visible defect. Neither the rows nor the six cells constitute independent replications.

After seeing this failure, we checked an alternative that retains high-confidence first alarms and flags pair differences above the largest healthy calibration spread (0.2 °C after rounding to tenths). It produced zero observed false alarms, but hidden noise recall fell to 21.90% and 22.76% and visible noise recall to 39.70% and 40.78%. Reject this as a general replacement. No field guarantee follows from zero observed errors.

## Publication decision

The credible extension to [Lebbie et al.](https://doi.org/10.58970/JSR.1258) is to measure how machine history and fault-mode supervision affect the choice of a follow-up sensor, and how acquisition success can diverge from alarm performance. Dynamic acquisition and [two-stage fault warning](https://doi.org/10.3390/s26165065) already exist. This work does not demonstrate priority or superiority over the original published systems.

Before a stronger claim, freeze a comparison giving all policies identical diagnostic annotations and a second comparison using only binary labels. Evaluate a fresh cohort with independent equipment IDs, fault-mode labels, full candidate measurements and known costs. Include weak noise and shifts in the healthy temperature distribution. Keep the one-point visible margin and one-per-100 alarm budget unchanged. Do not reuse these outcomes for confirmation.

## Reproduction and evidence

Run from the repository root with existing dependencies and AI4I files. Use python experiments/queue65.py on Windows, then exp65_verify.py and exp65_efficiency.py in experiments. Individual training takes schedule and seed arguments. Run exp65_regimes.py after regenerating the Experiment 64 engine predictions. Save Zenodo record 56358 API metadata and data.zip locally as data/exp65/meta.json and data/exp65/sensors.zip (MD5 d388b9733e9757b56f0c63eaa9343d20). Run exp65_sensor.py then exp65_gap.py. Logs, source data and row predictions remain local.

[Primary bounds](../results/exp65_paired.csv) · [Acquisition efficiency](../results/exp65_efficiency.csv) · [Engine bounds](../results/exp65_regime_bounds.csv) · [Sensor comparison](../results/exp65_sensor.csv) · [Temperature check](../results/exp65_gap.csv)
