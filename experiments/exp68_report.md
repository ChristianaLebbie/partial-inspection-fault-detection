# Experiment 68 — when should history override learned selection?

**Decision.** Use learned selection as the AI4I reference. Keep the simple most-recent vibration rule as the bearing location reference. No universal switching policy was supported on engines. A separate alarm safeguard guarantees that first alerts are retained, but does not guarantee the field false-alarm rate or improve detection everywhere.

## Policy and endpoint

The [primary protocol](exp68_protocol.md) requires two large readings in the same direction, with the most recent at most five inspection steps old. The candidate history rule ranks the most extreme standardized previous reading among sensors that can be newly acquired. The switch follows that choice only on the specified trigger. This mixes complete branch decisions, including their original alarm cutoffs. Each follow-up group is purchased once. Efficiency is net additional true detections over the initial alarm per 1,000 new sensor readings on all cases. Negative yield means the follow-up decision lost more detections than it added. Scores are not comparable across equipment as absolute utility, since event rates, group sizes and targets differ.

AI4I replays ten saved Experiment 67 prediction sets from 120 systems. For 707 C-MAPSS test trajectories, we refit the shared two-group detector, verified its learned scores against Experiment 64 within 0.0000001 and reconstructed the history branch. The endpoint there is remaining life at most 30 cycles. No engine visibility labels were invented. The data had been examined previously. This is a development analysis conditional on fitted predictions.

## Net additional true detections per 1,000 readings

| Equipment | Schedule | Learned | History | Switch |
|---|---|---:|---:|---:|
| AI4I | Random | 8.512 | 6.048 | 8.467 |
| AI4I | Rotating | 8.720 | 6.255 | 8.700 |
| FD001 | Random | 0.382 | 0.323 | 0.382 |
| FD001 | Rotating | 0.116 | 0.154 | 0.116 |
| FD002 | Random | 0.031 | 0.056 | 0.025 |
| FD002 | Rotating | 0.477 | 0.154 | 0.444 |
| FD003 | Random | −0.203 | −0.242 | −0.203 |
| FD003 | Rotating | −0.168 | −0.181 | −0.168 |
| FD004 | Random | −0.292 | −0.285 | −0.279 |
| FD004 | Rotating | −0.259 | −0.239 | −0.240 |

[Simultaneous bounds](../results/exp68_paired.csv) use 2,000 paired resamples by machine, shared across schedules and repeated seeds within domain. Fourteen of 34 criteria passed. Ten were false-alarm safeguards, three were gains over history and one was the rotating AI4I hidden-recall safeguard. None of ten comparisons established higher yield than learned selection.

- The switch changed 44 of 50,000 random and 29 of 50,000 rotating AI4I choices. Its yield differences versus learned were −0.045 [−0.162, 0.073] and −0.021 [−0.077, 0.036]. Neither proves equivalence.
- The trigger never fired on FD001 or FD003. It fired in about 10–13% of cases on FD002 and FD004. On triggered records the historical branch had lower net yield on FD002 and less negative yield on FD004. The latter still lost true detections relative to first only. Operating regimes can affect deviations from a pooled reference. These descriptive splits do not establish a causal effect.
- The AI4I visible recall changes versus first only were +0.85 [−1.86, 3.55] and −0.03 [−3.21, 3.15] percentage points. Both lower bounds missed the −1 margin. [Results by trigger](../results/exp68_by_trigger.csv) · [All seed results](../results/exp68_metrics.csv)

## Protecting visible faults

The primary switch can cancel initial alarms. Its simple union with all first alarms retained those detections, but the random AI4I upper false-alarm bound was 1.053 per 100 healthy cases. We therefore evaluated a [separately specified exploratory safeguard](exp68_supplement.md) on these same records.

If the first detector alarms, keep it and skip the second visit. Otherwise buy a follow-up and alarm only if its score exceeds its existing branch cutoff and reaches 0.90. Second views never enter later history, so skipping these visits does not alter future decisions. For any first alert A and follow-up condition B, the final decision is A OR B. Every positive case flagged by A remains flagged, including any visible fault. This invariant also retains every initial false alarm. A score of 0.90 is not a calibrated probability guarantee.

| AI4I | Visible recall | Hidden recall | False alarms per 100 | Simultaneous upper bound | Net yield |
|---|---:|---:|---:|---:|---:|
| Random | 81.1% | 57.7% | 0.754 | 0.950 | 6.352 |
| Rotating | 79.0% | 59.2% | 0.702 | 0.886 | 6.700 |

Every first alarm was retained. All ten [false-alarm upper bounds](../results/exp68_supplement_bounds.csv) passed in the separate family of 30 estimates. The symmetric lower endpoints can extend below zero. The stricter rule sacrificed substantial AI4I hidden recall relative to the primary switch (72.4% and 73.0%). It added true detections in eight settings and none on FD003. No yield gain over equally protected learned selection was statistically established. This variant is an option when preserving first alerts is mandatory, not a general solution. [Supplementary counts](../results/exp68_supplement.csv)

## Bearing location check

Using the [IMS run-held-out design](exp66_ims_protocol.md), we counted follow-ups reaching an eventual failure location that was missed on the first visit. Each cell is per 1,000 follow-ups in the last tenth of a run. These are location hits, not fault detections. The first two runs were primary. Run 3 is sensitivity only.

| Run | Schedule | Learned | Highest previous vibration | Switch |
|---|---|---:|---:|---:|
| 1 | Random | 118.06 | 495.37 | 408.10 |
| 1 | Rotating | 244.44 | 500.00 | 500.00 |
| 2 | Random | 426.26 | 755.56 | 668.69 |
| 2 | Rotating | 479.80 | 747.47 | 747.47 |
| 3 | Random | 466.90 | 477.25 | 468.09 |
| 3 | Rotating | 392.97 | 474.25 | 470.14 |

Requiring recent repeated evidence lost location hits under random acquisition. Under rotation, the switch matched simple history in both primary runs. Twenty schedules do not create twenty independent rigs. [All windows](../results/exp68_ims_summary.csv)

## Novelty assessment and limits

[Chen et al.](https://proceedings.mlr.press/v22/chen12c.html) already studied cascades that economize on feature evaluation. [Safety-first active sensor acquisition](https://doi.org/10.3390/s26165065) already considers conditional sensing for fault warning. [Lebbie et al.](https://doi.org/10.58970/JSR.1258) cover machine history and visibility. The possible extension is a paired account of when historical evidence changes inspection yield, which first detections are lost and what their guaranteed retention costs. Neither the logical union nor the threshold alone establishes novelty. This targeted comparison cannot confirm publication priority. External validation would require a frozen policy tested on untouched equipment with simultaneous first and follow-up measurements, actual sensor costs, fault onset and location labels. Neither switching superiority nor broad readiness for deployment follows here.

## Reproducibility

From the repository root use Experiment 64 engine inputs and saved engine predictions, Experiment 67 AI4I predictions, and the cited IMS feature files. Run python experiments/queue68.py on Windows or run exp68_engine.py for each FD001 through FD004. Then run exp68_verify.py, exp68_supplement.py and exp68_ims.py from experiments with Python. Use python experiments/exp68_check.py for a portable arithmetic check of published tables. Raw data, cached predictions and individual decisions stay local.
