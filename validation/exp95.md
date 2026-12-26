# Experiment 95 — FD004 validation on separate test engines

The bounded inspection correction ranked first on 248 test engines. Its average precision (AP) exceeded ordinary stacking by .001529. The adjusted interval extends from −.005888 to +.008267. The direction agrees with Experiment 94, but this test cannot rule out a loss. The prespecified superiority and inspection-value criteria both failed.

| Method | All-cycle AP | Final-cycle AP | Full minus method | Adjusted interval |
|---|---:|---:|---:|---:|
| Ordinary stacking | .835980 | .977139 | +.001529 | [−.005888, .008267] |
| Fast-rise anchor | .835982 | .977139 | +.001527 | [−.004115, .007079] |
| Bounded generic correction | .836421 | .977076 | +.001088 | [−.001502, .003726] |
| Bounded inspection correction | .837509 | .977651 | — | — |

## How independent was the test?

Models fit on training trajectories and separate source panels. The test file contains 41,214 cycles. For each engine we added the number of cycles until its last observation to the supplied final remaining life. A cycle is positive at 30 remaining cycles or fewer. Only 53 engines contributed the 864 positive cycles. The final-cycle metric uses one observation per engine and is descriptive. Its prevalence differs from the all-cycle task. Absolute AP is also not directly comparable with complete training trajectories in Experiment 94.

The [Experiment 64 protocol](../experiments/exp64_external_protocol.md) documents earlier use of this test set for a different comparison. The local NASA87 test copy matched the same file byte for byte and was excluded as a duplicate. These are held-out engines for this fit within the same simulated benchmark. They cannot provide a fresh equipment family or a completely untouched research holdout.

## Methods and uncertainty

The [protocol](exp95_protocol.md) preceded fitting. Seed 0 uses simulated random group acquisition with schedule seeds 100 and 95100 on training and test respectively. Operating-condition normalization and sensor retention use training rows. The three experts use current measurements, gated history and a GRU with internal training-engine validation. Ordinary stacking fits on grouped out-of-fold Experiment 57 training predictions. The transfer correction fits only on FD001–003. The [Experiment 94 rule](exp94.md) bounds the change from the fast-rise anchor by 0.5 log-odds units. The generic comparator omits the additional inspection features. Test labels are opened after all scores are fixed.

We resampled entire engines 20,000 times with the same multiplicities for each method. Two-sided percentile intervals use tails of 1/120 for three comparisons at family level 5%. They condition on one fit and schedule. Resampling cannot add independent fault cases. No inference about a 1% false-alarm operating point follows from AP.

## Originality assessment for Chapter 6

[Coursey and colleagues](https://dx-2023.sai.tugraz.at/DX23_Coursey_et_al.pdf) address C-MAPSS remaining-life estimation in the presence of missing data. [GRU-D](https://arxiv.org/abs/1606.01865) incorporates observation intervals and masks. [The negative transfer survey](https://www.ieee-jas.net/en/article/doi/10.1109/JAS.2022.106004) covers methods for limiting harmful transfer. These precedents make history, missing-data handling and transfer control insufficient as individual first-use claims.

The narrower contribution is a bounded adjustment to stacked fault rankings based on inspection revisits, tested against an otherwise matched generic adjustment. The observed incremental AP gain of .001088 remains uncertain. This study tests the regular-cycle branch only. It neither validates the irregular fallback on new equipment nor establishes publication priority. The supported conclusion is a small directional replication with explicit uncertainty. Prior-art comparison and empirical superiority are separate questions.

## Reproduction

Run python experiments/exp95_fit.py, python experiments/exp95.py and python experiments/exp95_check.py in order from the repository root. Supply the local C-MAPSS data, Experiment 64 external files and Experiment 57 caches. The check independently reconstructs label counts and baseline AP and verifies paired differences. Raw predictions and datasets stay local.

[Fit](../experiments/exp95_fit.py) · [Evaluation](../experiments/exp95.py) · [Checks](../experiments/exp95_check.py) · [Aggregate results](../results/exp95_fd004.csv)
