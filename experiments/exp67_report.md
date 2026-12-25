# Experiment 67 — does a hybrid inspection improve yield?

## Design and interpretation

The [protocol](exp67_protocol.md) fixed the decision rule and inspection efficiency criterion before fitting. The primary AI4I measure is the number of additional true detections, net of lost detections relative to first inspection alone, per 1,000 extra sensor readings. All follow-up readings on healthy and faulty records count. Each record receives one follow-up group. Sensor overlap makes the number of added readings vary. This measure assumes equal cost per reading and does not measure money, energy or time. The reference detector is calibrated separately. The ratio reflects the entire decision rule, including alarm thresholds.

The hybrid follows the learned binary router unless a missing sensor's most recent earlier reading is at least three median absolute deviation units from its fitting median. It then follows the largest such deviation. When scores tie it prefers fewer added readings. The same first inspections, detector, calibration splits and labels are used across acquisition policies. As in Experiment 66, only binary fault labels enter training. The gain policies are tree adaptations of [loss-reduction regression](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf).

## AI4I results and decision

**Keep the learned rule as the reference on AI4I.** The hybrid passed 10 of 16 planned checks. It improved net detections per 1,000 added readings against four alternatives on both schedules, but showed no reliable gain over the learned rule. The planned joint objective was not met.

| Policy | Random yield | Rotating yield | Random hidden recall | Rotating hidden recall |
|---|---:|---:|---:|---:|
| Learned | 8.51 | 8.72 | 72.77% | 73.17% |
| Hybrid | 8.31 | 8.52 | 70.74% | 71.35% |
| Log gain per reading | 7.65 | 7.64 | 68.53% | 69.05% |
| Log gain | 6.89 | 6.83 | 72.14% | 72.52% |
| Brier gain | 6.75 | 6.78 | 73.05% | 73.16% |
| Prior reading | 6.05 | 6.26 | 58.03% | 59.25% |

All 10 runs and 50 outer folds were verified. The 2,000 paired system resamples give approximate simultaneous 95% intervals across the 16 comparisons conditional on the fitted predictions. The hybrid minus learned yield differences were −0.197 [−0.522, 0.128] for random and −0.199 [−0.518, 0.120] for rotating. Neither establishes a difference or equivalence. The historical override changed the learned action on 531 of 50,000 random and 433 of 50,000 rotating record-seed observations.

Hybrid hidden recall fell 2.02 and 1.81 percentage points below learned. Visible recall versus first only changed by +0.85 [−1.52, 3.21] and −0.03 [−2.86, 2.80] points. Neither schedule ruled out a loss greater than the permitted one point for either safeguard. Hybrid false alarms per 100 healthy records were 0.562 and 0.524, with upper bounds 0.735 and 0.691. Both passed.

The main conclusion is specific to these reused systems and schedules. Repeated seeds do not establish fresh replication. The method uses fewer readings than some competitors, but the evidence does not support general superiority or a claim of publication priority.

[Per-seed counts and yields](../results/exp67_yields.csv) · [Means](../results/exp67_means.csv) · [Simultaneous intervals](../results/exp67_paired.csv) · [Override audit](../results/exp67_switches.csv)

## Bearing location test

The runs use the [same IMS feature tables and end-location assumptions as Experiment 66](exp66_ims_protocol.md). The hybrid uses the highest previous standardized vibration if it reaches three units, otherwise the learned rule. No test-run end locations enter the choices. Each policy acquires exactly one additional bearing per snapshot. The table counts how often that follow-up reached an eventual failure location missed by the first visit, per 1,000 follow-ups in the final tenth of each run. This is a location measure, distinct from the fault-detection yield above.

| Run | Schedule | Hybrid | Highest prior vibration | Learned |
|---|---|---:|---:|---:|
| 1 | Random | 495.37 | 495.37 | 118.06 |
| 1 | Rotating | 500.00 | 500.00 | 244.44 |
| 2 | Random | 755.56 | 755.56 | 426.26 |
| 2 | Rotating | 747.47 | 747.47 | 479.80 |
| 3, sensitivity | Random | 474.09 | 477.25 | 294.74 |
| 3, sensitivity | Rotating | 472.59 | 474.25 | 392.97 |

The hybrid met the directional criterion in both primary runs. The threshold triggered on 12,599 of 12,600 primary follow-ups across repeated schedules. This explains why the results match prior vibration alone. There is no evidence that the learned component added value here. Run 3 remained exploratory because its file count differs from older documentation. The same rig and repeated schedules cannot support a fleet-wide claim. End locations give no exact onset time, so the bearing check cannot establish detection recall or false-alarm protection. [All evaluation windows](../results/exp67_ims_summary.csv)

## Reproduction

Use the existing repository dependencies and input data specified in [Experiment 66](exp66_report.md). Run python experiments/queue67.py on Windows, or run experiments/exp67_acquire.py for each schedule and seed. Then run experiments/exp67_verify.py with Python to reconstruct the decisions and simultaneous intervals. Run experiments/exp67_ims.py for the independent-run location analysis. Use python experiments/exp67_check_tables.py for a standard-library check of the published tables without training data. The latter does not recompute bootstrap intervals. Inputs and individual predictions remain local.
