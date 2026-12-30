# Experiment 141 | Should a suspect reading be allowed to cancel an equipment warning?

Exploratory follow-up to Experiments 138–140. The same 218 PHM08 engines are replayed over nine schedules with and without simulated errors. No inspection priority. An equipment warning is counted as correct within 30 remaining cycles. A false alarm outside this window is not proof of a healthy engine.

## Direction of the change

Among decisions with injected errors where the detector flags a reading and the proposed action changes the equipment decision, each change either corrects or introduces an error. These are repeated decisions, not independent failures.

| Action | Adding a warning: corrected / changed | Withdrawing: corrected / changed | Difference in percentage points (95% interval) |
|---|---:|---:|---:|
| Exclude |3471 / 5464 (63.5%)|9336 / 20740 (45.0%)|18.5 (7.3 to 30.0)|
| Replace |1909 / 3069 (62.2%)|8929 / 19832 (45.0%)|17.2 (6.0 to 28.9)|

The comparison resamples 218 whole engines 10,000 times, keeping each engine's schedules and perturbations together. Intervals are unadjusted and conditional on the models and simulated error mix. The groups are different inspections. The contrast is descriptive, not the causal effect of reversing a decision. In each of four pooled groups by recent companion coverage (all 13 observed within three cycles versus fewer) and gap since the target was last observed (up to three cycles versus longer), additions were more often corrective than withdrawals. Some individual replays do not follow this pattern. This does not establish that age alone improves prediction.

## Can an engine-level bound protect all warnings?

The score is the maximum of the original margin and the minimum of the sensor flag margin and six alternative diagnostic margins across three recent inspections. Its zero cutoff reproduces Experiment 139 exactly. Higher thresholds can suppress genuine alerts.

| Leave-one-engine-out replay | Conditions at or below 1% | Lost first true alerts on intact histories | All lost true decisions |
|---|---:|---:|---:|
| Protected rule from 139 |13/18|0/3911|0|
| Control worst schedule false-alarm fraction |18/18|2720/3911|97752|
| Control any false alarm per engine |18/18|3881/3911|359818|
| Restore original warnings after either control |13/18|0/3911|0|

All these checks reuse the same benchmark. Do not adopt either stringent rule. The original alarms alone breach the 1% limit in five conditions. Under a strict preserve-every-alarm policy this makes the joint target infeasible in those conditions. Preserving only genuine alarms would require reliable discrimination before the outcome is known.

## Statistical scope

For a fixed scoring rule and exchangeable engine histories with the same schedule and perturbation design, the second largest of 218 calibration engine maxima gives a marginal probability at most 2/219 (0.913%) of any false alert on one new engine, using strict exceedance. This is averaged over random calibration sets. The one-sided 95% upper tolerance endpoint for the rank rule is 2.157%, not a 1% conditional certificate. See [Bates et al.](https://arxiv.org/abs/2104.08279).

For the other rule, the bounded loss is each engine's maximum false-alarm fraction across the 18 conditions. Select the smallest nonnegative threshold with (sum of calibration losses + 1)/(n+1) at most 0.01. This controls expected loss under the assumptions of [conformal risk control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). The threshold fitted on all engines and its adjusted calibration score are in exp141_bound.csv. The replay table instead leaves one engine out at a time. Prior adaptive use of these engines means these theoretical results are not a prospective certificate for this study. Neither controls unknown distribution shifts.

## Proposed paper question

When only some readings are available, should the evidence needed to withdraw an existing warning exceed the evidence needed to add one? [NASA engine fault diagnosis](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20030067984.pdf) considers sensor and component faults jointly, and [observer-based sensor fault accommodation](https://www.sciencedirect.com/science/article/pii/S0959152425002380) addresses reconstruction. The specific contribution to investigate is a direction-dependent decision test with early warning losses reported separately under partial inspection. The calibration tools and general idea of sensor replacement are established. This study is not a priority search or proof of publication-level originality. Freeze the proposed asymmetry and compare to symmetric decisions on unused equipment before claiming generalisation.

Run both experiments/exp141.py and experiments/exp141_disagreements.py with arguments ../exp138_cache ../exp139_new ../exp140_new from the repository root, then run experiments/exp141_check.py.
