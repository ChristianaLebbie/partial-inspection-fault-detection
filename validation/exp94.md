# Experiment 94 — When should an inspection correction transfer?

## Chapter 6 findings

The schedule-dependent rule improved average precision (AP) over ordinary stacking in 15 of 15 paired seed comparisons. The prespecified test required positive adjusted lower bounds on all five panels. Four passed. The exception was FD004, where the data allow a small loss as well as a gain. The seeds share equipment and cannot be counted as independent replications.

| Panel | Ordinary stack | Experiment 93 | Experiment 94 | AP change vs stack | Adjusted interval |
|---|---:|---:|---:|---:|---:|
| FD001 | .972117 | .971864 | .973727 | +.001610 | [.000507, .002825] |
| FD002 | .967955 | .970863 | .969966 | +.002011 | [.001383, .002747] |
| FD003 | .968326 | .972044 | .970838 | +.002512 | [.000978, .004309] |
| FD004 | .953954 | .955699 | .955206 | +.001253 | [−.000782, .002717] |
| SCANIA | .037895 | .031138 | .040056 | +.002162 | [.000135, .008041] |

The rule recovered FD001 and SCANIA at a cost. Mean AP fell relative to Experiment 93 on FD002, FD003 and FD004. On FD004, 20,000 paired draws also put the original Experiment 93 difference of +.001745 in [−.002694, .004720]. Additional draws improve numerical precision without adding new engines. Both estimates remain uncertain.

## Mechanism

FD001 lost heavily in one Experiment 93 seed. SCANIA lost in all three. Only 14.6% of successive truck readouts were one step apart. This suggested checking transfer across different acquisition schedules. Equipment type and schedule coincide here, so this design cannot isolate sampling irregularity as the cause.

Let c be ordinary stack log odds, a the [plain smoother](exp91.md), and s the [source-trained correction score](exp93.md). On regular cycle data the score is max(c,a) + 0.5 tanh(s − c). The source fit excludes the target engine panel. On irregular truck data the score is a. The branches use known acquisition metadata. No future visits select the branch. The rule was designed after earlier experiments on these same datasets.

The bound gives a concrete ranking property. On the regular branch each score moves by at most 0.5 from max(c,a). Hence two anchor scores separated by more than 1 cannot reverse order, because their corrections differ by at most 1. This limits disruption of well-separated pairs but supplies no AP or false-alarm guarantee.

## What is attributable to inspection history?

Replace s with the generic correction fitted without the additional inspection features. Keep the bound, anchors, source panels and schedules fixed. Positive differences favor the full feature bundle.

| Panel | Full minus generic AP | Adjusted interval |
|---|---:|---:|
| FD001 | +.000544 | [.000200, .000929] |
| FD002 | +.000551 | [.000274, .000854] |
| FD003 | +.000715 | [.000221, .001257] |
| FD004 | +.000362 | [−.000359, .000933] |
| SCANIA | 0 | Identical by design |

The first three panels also beat the anchor alone. These small gains support an incremental role for same-group revisit information, group-filtered smoothing and their interactions as a bundle. The comparison does not separate those individual features. SCANIA uses only ordinary smoothed scores, so its improvement cannot be credited to that bundle.

## Originality and limits

[GRU-D](https://arxiv.org/abs/1606.01865) uses observation masks and intervals. [A Survey on Negative Transfer](https://www.ieee-jas.net/en/article/doi/10.1109/JAS.2022.106004) describes approaches to avoiding harmful transfer. [Fault detection in robotic manufacturing](https://www.sciencedirect.com/science/article/pii/S2666351125000300) uses temporal probability smoothing. The narrower contribution evaluated here combines a bounded correction of inspection-history scores with an acquisition-schedule fallback. The strongest evidence is the matched incremental result on three engine panels. The comparisons do not establish first use, publication-level originality or generalization to new equipment families.

Four engine panels share one simulation benchmark. The single irregular fleet uses only the fallback. Independent testing should cross schedule and equipment type, holding out entire machines and freezing the branch rule before collection. AP evaluates ranking only. Neither sensitivity at a fixed alarm limit nor inspection savings was measured.

## Reproduction

[Protocol](exp94_protocol.md) committed before calculating new scores. Run python experiments/exp94.py and python experiments/exp94_check.py from the repository root with local Experiment 57 caches and the Experiment 93 dependencies. Checks reproduce earlier AP, test the bound and fallback, and verify all 21 contrasts and 15 paired rows. Equipment is resampled jointly across methods and seeds, conditional on frozen predictions. Two-sided percentile intervals use tails of 1/840 for Bonferroni family level 5% across 21 tests. FD004 uses 20,000 draws and other panels use 4,000, so only about five draws populate each extreme tail outside FD004. Adjustment does not cover prior design searches.

[Seed scores](../results/exp94_seeds.csv) · [All comparisons](../results/exp94_tests.csv) · [Implementation](../experiments/exp94.py) · [Verification](../experiments/exp94_check.py)
