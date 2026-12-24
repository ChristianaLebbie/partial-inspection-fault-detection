# How Experiment 62 relates to prior work

| Existing work | What is already covered | Question for this study |
|---|---|---|
| [Autran et al., AI4I-PMDI](https://doi.org/10.1016/j.procs.2024.09.546) | The modified industrial benchmark, irregular acquisition and classification | Does the result depend on how controls are assigned? |
| [Lebbie et al., Hidden Faults Under Partial Sensor Acquisition](https://doi.org/10.58970/JSR.1258), especially pp. 426–427 | Hidden versus visible faults, history gains, mode-specific losses, alarm budgets and calibration | Does interacting score disagreement with reading age add value beyond a matched stack and fixed histories? |
| [Che et al., GRU-D](https://doi.org/10.1038/s41598-018-24271-9) | Using missingness and elapsed time as model inputs | Does a simple interaction improve on age main effects and permuted age features? |
| [Lin et al., multi-sensor fault diagnosis](https://doi.org/10.1016/j.aei.2025.103595) | Fusion with missing machinery signals | Can a decision rule protect visible faults while recovering hidden ones under partial inspections? |
| [Tong et al., Neyman–Pearson classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) | Controlling false positives through decision thresholds | How often does a calibration target transfer to held-out machines? A sample quantile offers no formal guarantee here. |

## What the follow-up analysis can establish

The paired schedule audit compares the same underlying fault record and outer split under two acquisition policies. It counts changed alarms separately for faults whose visibility changes and for records with the same current control. This helps distinguish a change in the mix of evaluated faults from changes in alarm decisions. Both fitting and calibration change with the schedule. Differences cannot be attributed to a single sensor or to age alone.

The schedule audit was added after early results were observed. Report it as exploratory. Repeated schedules do not create independent faults. This targeted review does not establish priority. A publication claim should identify the incremental evidence relative to the earlier paper and test it on independently collected machines with defensible visibility labels.
