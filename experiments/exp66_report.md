# Experiment 66 — what survives equal label access?

## Design

The [protocol](exp66_protocol.md) removes the diagnostic-mode advantage in Experiment 65. For a positive training row we ask which follow-up group produced a higher score when the detector was trained on other machines. The router learns to predict that group or a separate healthy class. The three gain policies use exactly the same cross-fitted predictions and binary labels. Expert fault mappings enter only after decisions for evaluation. Every rule buys one extra visit, with different numbers of new sensor readings. All use the split thresholds from Experiment 64.

Log gain adapts the loss-reduction objective in [Gadgil, Covert and Lee (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) using trees. The other two policies normalize by new readings or use Brier loss. These are controlled implementations of objectives, not comparisons to original trained systems. Seeds 6600–6604 reuse 120 AI4I systems in five grouped outer folds per schedule and seed. Predictions are conditional on this development design.

## Equal-label results and decision

All 10 runs and 50 grouped test folds were checked against saved predictions. Four of ten planned bounds passed. The router used fewer readings, but did not consistently improve detection or protect visible faults across schedules.

| Schedule | Policy | Hidden recall % | Visible recall % | False alarms per 100 | New readings per visit |
|---|---|---:|---:|---:|---:|
| Random | Binary router | 74.96 | 82.08 | 0.624 | 1.400 |
| Random | Log gain | 75.54 | 81.68 | 0.630 | 1.780 |
| Random | Per reading | 71.83 | 81.94 | 0.636 | 1.489 |
| Random | Brier | 75.28 | 81.74 | 0.620 | 1.769 |
| Rotating | Binary router | 74.43 | 83.25 | 0.624 | 1.318 |
| Rotating | Log gain | 75.52 | 83.80 | 0.644 | 1.740 |
| Rotating | Per reading | 71.89 | 83.98 | 0.628 | 1.430 |
| Rotating | Brier | 74.77 | 83.83 | 0.628 | 1.785 |

The [primary simultaneous bounds](../results/exp66_paired.csv) use 2,000 paired system resamples across both schedules and all five seeds. Only the random comparison with the per-reading policy cleared zero for hidden recall (+3.13 percentage points, 95% interval +0.03 to +6.24). Neither small deficit versus log gain established inferiority or equivalence. Both false-alarm upper bounds were below one. Visible recall relative to the original first detector changed by +3.50 points [0.14, 6.86] and −0.35 [−2.85, 2.15]. The second lower bound misses the −1 margin.

The [acquisition audit](../results/exp66_efficiency.csv) found 21.4% and 24.2% fewer added readings than log gain. The router acquired the revealing group on 89.46% and 89.56% of initially hidden cases, compared with 79.35% and 82.03%. Access to the right group did not ensure an alarm.

An [exploratory yield calculation](../results/exp66_yield.csv) divides the net number of extra true positives versus initial-only alarms by all extra readings, then averages over seeds. Per 1,000 added readings, the router gained 9.49 and 9.37 true positives versus 7.50 and 7.24 for log gain. All six paired differences versus the three controls had positive lower bounds in a separate simultaneous family. This endpoint was added after initial results. It is sensitive to fault prevalence, values all readings equally and does not price false alarms. It cannot replace the planned criteria.

**Publication assessment.** The defensible finding concerns the difference between efficient acquisition and successful detection. The study has not demonstrated general superiority or priority. A confirmatory study would need a new cohort, equal binary supervision, independent onset and location labels, a locked cost definition and strong simple comparators. Include the recent-reading rule below. Do not tune the acceptance margins on these runs.

## Temperature robustness

We retained Experiment 65 choices and evaluated the largest pair difference from the current and previous four inspections within each 50-second episode. The threshold is the largest healthy calibration spread rounded to tenths (0.2 °C). The high-confidence first alarm is also retained.

| Schedule | Defect | Hidden recall | Visible recall | False alarms per 100 healthy rows |
|---|---|---:|---:|---:|
| Random | Offset or drift | 96.60% | 100% | 0 |
| Rotating | Offset or drift | 98.80% | 100% | 0 |
| Random | Noise | 71.68% | 79.91% | 0.055 |
| Rotating | Noise | 77.33% | 79.76% | 0.060 |

This rule addresses the large rotating false-alarm rate seen previously. It did not preserve the earlier visible noise recall of 96.37% and 97.77%. Uniform selection reached 73.12% hidden noise recall under random inspection, above the adaptive policy. Retaining an earlier alarm can increase recall without locating the defect at the current instant. These are dependent observations from the [same underlying recording](https://doi.org/10.5281/zenodo.56358). The design followed prior inspection of these outcomes. [All temperature results](../results/exp66_temporal.csv)

## Separate bearing tests

The [held-out run check](exp66_ims_protocol.md) uses [NASA IMS](https://data.nasa.gov/dataset/ims-bearings) with [feature tables from Hora and Rezapour](https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning). For each primary run we train the location selector only on the other run. Its target is the highest current standardized vibration among remaining bearings during late training snapshots. Inputs are initial vibration and strictly previous history. Each run is normalized using the opening fifth of its first readings.

When the initial check missed the eventual failure location, how often did the second check reach it in the final tenth of the run?

| Held-out run | Schedule | Learned | Highest prior standardized vibration | Uniform |
|---|---|---:|---:|---:|
| 1 | Random | 25.06% | 99.91% | 66.23% |
| 1 | Rotating | 49.58% | 100% | 64.03% |
| 2 | Random | 59.56% | 99.59% | 33.77% |
| 2 | Rotating | 63.32% | 99.80% | 34.19% |

The simple history rule also beat the learned selector in the 5% and 20% windows on these two runs. Run 3 was an exploratory sensitivity check because of a [documentation discrepancy](https://doi.org/10.5802/crmeca.332). The learned rule reached 61.28% and 52.19% there, compared with 64.48% and 63.44% for the prior-reading rule. The same rig, two primary runs, different numbers of affected bearings, and repeated schedules do not support fleet inference. End locations cannot establish fault onset. These are location hit rates, not fault recall or false-alarm estimates. The check adapts the selection principle rather than transferring a fitted AI4I model. [All windows and controls](../results/exp66_ims_summary.csv)

## Reproduction

Use the repository dependencies and original AI4I data. From the root run python experiments/queue66.py on Windows or run exp66_acquire.py with random or rotating and each seed. Run exp66_verify.py, exp66_efficiency.py and exp66_yield.py. Run exp66_temporal.py with the original Experiment 65 temperature inputs and saved predictions. Place test1_features.csv through test3_features.csv from the cited repository under data/exp66 and verify [hashes](../results/exp66_ims_sha256.txt). Run exp66_ims.py. Raw data and row-level predictions stay local.
