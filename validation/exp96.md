# Experiment 96 — External validation of the FD004-trained method

## Chapter 6 result

On 218 previously unused PHM08 engine trajectories, the FD004-trained pipeline improved average precision (AP) from 0.972927 to 0.974342. The paired gain was 0.001414 (adjusted interval 0.000664 to 0.002176). The full method also exceeded a matched correction without the additional inspection features by 0.000392 (0.000143 to 0.000649). Both prespecified criteria passed. The second contrast isolates a small incremental benefit from the inspection feature bundle beyond the generic correction. The gain over stacking is about 0.14 AP percentage points. Its operational importance at a fixed alarm rate was not tested.

| Comparator | AP | Full minus comparator | Adjusted interval |
|---|---:|---:|---:|
| Ordinary stacking | .972927 | +.001414 | [.000664, .002176] |
| Fast-rise anchor | .973347 | +.000995 | [.000410, .001606] |
| Bounded generic correction | .973949 | +.000392 | [.000143, .000649] |
| Bounded inspection correction | .974342 | — | — |

Differences use unrounded scores. All three intervals exclude zero. These are paired equipment bootstrap results conditional on this fit and inspection schedule.

## Which claim passed?

The [FD004 test](exp95.md) measured the effect on 248 truncated FD004 trajectories. Its gain was +.001529 with an interval spanning zero. Here the same training procedure transferred successfully to different, complete PHM08 trajectories. The studies differ in endpoint prevalence and follow-up. We did not pool them or replace the FD004 interval. The supported claim is external superiority of the FD004-trained pipeline on PHM08. Within FD004, superiority remains uncertain.

## Data and separation

[NASA's PHM 2008 Challenge](https://catalog.data.gov/dataset/phm-2008-challenge) describes the aircraft engine benchmark. The NASA archive download failed, so we used the [RUL-Net mirror](https://github.com/LahiruJayasinghe/RUL-Net/blob/master/PHM08/train.txt) with its [data description](https://github.com/LahiruJayasinghe/RUL-Net/blob/master/PHM08/readme.txt). We could not verify byte identity against NASA's archive. The challenge's run-to-failure training file served exclusively as our evaluation cohort. We did not infer labels for the hidden challenge test set.

No previous use surfaced in the project's experiment and validation records. The audit found zero exact 21-sensor row matches against all eight C-MAPSS training and test tables. This screens for direct duplicates. It cannot establish independent simulation mechanisms or real-world generalization.

The [protocol](exp96_protocol.md) was recorded before fitting. A three-setting lookup failed before any predictions because setting three differed between releases. We documented the amendment before training and mapped the six regimes using the first two rounded settings. This assumes comparable regimes and does not establish physical equivalence of the third setting.

## Evaluation

The three experts and ordinary stack use FD004 training data with grouped out-of-fold expert scores for the stack. The correction uses FD001–003. The model receives only the scheduled sensor group per visit. Training seed 0 and target inspection schedule 96100 were fixed. No target labels fit the model. The current score and recent average define the fast-rise anchor. A bounded update uses the same formula in the generic and full models. Only the full version includes the distinct-group smoother, same-group revisit features and their interactions with recent change.

All 45,918 cycles were scored. The 6,758 positive cycles are the last 31 observations of each engine, including the 30-cycle boundary. One engine contributes many related observations. The 20,000 paired draws resampled entire engines with replacement using identical weights across methods. Two-sided 98.333% percentile intervals adjust for three comparisons at family level 5%. The analysis does not estimate variation over new training seeds or different acquisition policies.

## Originality assessment

| Existing work | What this experiment tests beyond that precedent |
|---|---|
| [GRU-D](https://arxiv.org/abs/1606.01865) incorporates missingness and elapsed time. | Whether explicit revisit features improve a bounded correction after experts have already incorporated history. |
| [Coursey et al.](https://dx-2023.sai.tugraz.at/DX23_Coursey_et_al.pdf) address missing data in C-MAPSS remaining-life prediction. | Binary fault-window ranking under scheduled partial inspection, with an external test and paired feature removal. |
| [Negative transfer survey](https://www.ieee-jas.net/en/article/doi/10.1109/JAS.2022.106004) covers mitigating harmful transfer. | Whether a bounded inspection correction improves on the same bound applied to generic inputs. |

The narrow contribution supported here is an externally tested incremental benefit of inspection-revisit features in bounded fault ranking. The experiment does not identify a single causal feature or test the irregular-sampling branch. The literature comparison is focused, and the cited papers are not direct head-to-head benchmarks. First use and publication-level originality cannot be certified from these comparisons alone.

## Reproduction

Save [the source file](https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/PHM08/train.txt) as data/exp96_mirror.txt. The [verification script](../experiments/exp96_check.py) records the exact file checksum. Supply the local Experiment 57 prediction caches, C-MAPSS training data and Experiment 64 external tables. From the project root run in order:

1. python experiments/exp96_fit.py
2. python experiments/exp96.py
3. python experiments/exp96_check.py

The check reconstructs labels by counting visits backward, verifies input alignment, checks baseline AP and recomputes differences from exported scores. Raw data and per-cycle predictions remain local.

[Aggregate results](../results/exp96_phm08.csv) · [Model fit](../experiments/exp96_fit.py) · [Paired evaluation](../experiments/exp96.py)
