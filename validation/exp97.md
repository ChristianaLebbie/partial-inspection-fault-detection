# Experiment 97 — How often does the method win on FD004?

## Chapter 6 finding

On the same 248 FD004 test engines, the bounded inspection correction outperformed ordinary stacking on 19 of 20 independently randomized inspection schedules. Mean average precision (AP) rose from 0.823924 to 0.826345. It also beat the matched generic correction on 19 of 20 schedules. Each two-sided exact sign test gave an adjusted p-value of 0.0000801. These results support a greater than even chance of winning when the schedule changes on this fleet. The size of the gain on other engines remains uncertain.

| Reference | Mean AP | Mean gain | Schedule wins | Adjusted engine interval for gain |
|---|---:|---:|---:|---:|
| Ordinary stacking | .823924 | +.002421 | 19/20 | [−.004746, .010225] |
| Bounded generic correction | .825520 | +.000825 | 19/20 | [−.001800, .003513] |
| Full bounded correction | .826345 | — | — | — |

The smallest and largest changes against stacking were −.000607 and +.004604. Against the generic correction they were −.000887 and +.002521. The two sign tests concern win frequency. They do not establish a positive population mean across engines. The primary equipment test did not pass for either comparison. Both intervals allow a loss.

## Why the tests differ

Each schedule independently assigns a uniformly drawn sensor group at every visit. The fixed fleet, base fit, training mask and labels are shared. The sign test changes only which readings are available. By contrast the paired bootstrap changes which engines appear, including which 53 engines with positives are represented and how often. There are 41,214 cycles and 864 positive cycles per schedule. Twenty repeats still represent 248 engines.

The [locked protocol](exp97_protocol.md) uses the Experiment 95 fit, Experiment 94 regular-cycle update and all FD004 test cycles with at most 30 remaining cycles labeled positive. Training seed 0 was fixed. The original schedule 95100 reproduced the ordinary stack scores with maximum absolute error zero and was excluded. Schedules 97000–97019 each yield one AP per method. The bootstrap uses 5,000 joint engine draws, preserving every engine's trajectory and using identical multiplicities across methods and schedules. Within each draw we average the paired AP changes over schedules. The 97.5% percentile intervals adjust for two contrasts. Exact sign tests are separately Bonferroni-adjusted for two controls. These are repeated evaluations of a previously examined benchmark, conditional on one fitted pipeline.

## Methodological contribution and prior work

The specific hypothesis is that same-group revisit timing, changes in scores between visits, group-filtered history and their interactions improve a bounded ranking correction. The matched generic control keeps the bound, base experts, source panels and update rule. Removing the additional features reduced win frequency on this fleet. The contrast tests the bundle. It cannot assign the gain to timing alone.

| Prior work | Established idea | Distinction tested here |
|---|---|---|
| [Turbofan stacking preprint](https://arxiv.org/abs/2608.27940) | Two-level stacking for remaining-life estimation on FD001 and FD003 | Binary fault-window ranking on FD004 under randomized partial observations |
| [Coursey et al.](https://dx-2023.sai.tugraz.at/DX23_Coursey_et_al.pdf) | Self-supervised imputation for prognostics | Adjust a stack score using observed group history without requiring full reconstruction |
| [GRU-D](https://arxiv.org/abs/1606.01865) | Missingness masks and elapsed time | Assess incremental group-revisit features after the sequence expert |
| [Negative transfer survey](https://www.ieee-jas.net/en/article/doi/10.1109/JAS.2022.106004) | Limiting harmful model transfer | Hold the bounded transfer rule fixed while removing the inspection features |

The contribution supported by Experiments [96](exp96.md) and 97 is evidence that the added features improve external PHM08 ranking and win frequently across FD004 schedules. The two studies answer different questions. This focused review does not establish first use or guarantee publication. The papers above provide context and were not evaluated as numerical baselines. The study does not test cost, alarm thresholds or deployment safety.

## Reproduction

Use the same local datasets and Experiment 57 and 95 caches as [Experiment 95](exp95.md). From the repository root run python experiments/exp97_fit.py, python experiments/exp97.py and python experiments/exp97_check.py. The checks independently regenerate schedules, reconstruct baseline AP, verify the mean gains and calculate the exact sign probabilities from binomial coefficients.

[All schedule scores](../results/exp97_schedules.csv) · [Statistical tests](../results/exp97_tests.csv) · [Fit](../experiments/exp97_fit.py) · [Evaluation](../experiments/exp97.py) · [Verification](../experiments/exp97_check.py)
