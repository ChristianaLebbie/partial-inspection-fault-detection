# Experiment 93 — Can inspection history improve ranking on another engine panel?

## Chapter 6 finding

In Experiment 92 the fixed response to rising and falling scores improved FD003 in three seeds but lost on FD004 in two. We replaced that response with a correction learned on other engine panels. Both FD003 and FD004 then beat ordinary stacking in every seed. The adjusted interval excluded zero for FD003. FD004 improved on average, but the interval allows a loss. The correction reduced mean AP on FD001 and SCANIA. It should not replace the baseline across equipment.

| Panel | Ordinary | Generic correction | Full correction | Full minus ordinary, adjusted interval |
|---|---:|---:|---:|---:|
| FD001 | .972117 | .971944 | .971864 | [−.004214, .003163] |
| FD002 | .967954 | .969840 | .970863 | [.001580, .004449] |
| FD003 | .968326 | .971026 | .972044 | [.000212, .006980] |
| FD004 | .953954 | .955510 | .955699 | [−.002448, .004688] |
| SCANIA | .037895 | .036505 | .031138 | [−.017918, .002276] |

The full method also beat simple averaging and Experiment 92 with positive adjusted lower bounds on FD002 and FD003. On FD004 the generic correction alone accounts for .001556 of the .001745 observed gain over ordinary stacking. This decomposition compares fitted scores and cannot establish causality.

## What the inspection features contribute

The generic correction uses ordinary and individual expert log odds, log time, the plain smoother and the current deviation from that smoother. The full version adds the distinct-group smoother, change in stack log odds since the last strictly earlier visit to the same group, log time gap, availability and interactions with current deviation. The same-group comparison concerns two stack scores, not raw sensor values.

The adjusted AP contrast against the generic model was positive on FD002 (+.001023, interval [.000413, .001716]) and negative on SCANIA (−.005367, interval [−.010478, −.001822]). The other three intervals included zero. This isolates evidence for the added features as a bundle on FD002. It does not identify which individual feature helped. The SCANIA result cautions against transferring corrections between cycle-indexed engines and trucks with different time units and endpoint definitions.

## Originality assessment

[GRU-D](https://arxiv.org/abs/1606.01865) already incorporates missingness masks and time gaps. [Cross-domain remaining-life prediction](https://www.sciencedirect.com/science/article/pii/S0360835224006636) already studies transfer across operating conditions. [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1) provides the prediction-combination precedent. These works address related components and do not provide direct numerical comparators for this binary ranking task.

The specific contribution tested here is whether same-group revisit information changes the value of a score deviation when the correction is learned on other panels. The matched comparison finds opposite effects on FD002 and SCANIA. This is evidence of a transfer limitation and a panel-specific benefit. The focused literature review cannot establish first use, and the results cannot substantiate a generally superior original algorithm.

## Design and verification

The [protocol](exp93_protocol.md) was committed before fitting. For each seed, standardized L2 logistic models train on three source panels for an engine target or all four for SCANIA. The correction never fits on target labels. Frozen Experiment 57 base scores remain target-domain grouped out-of-fold predictions. These are familiar benchmarks, not independent external validation of the entire pipeline. AP measures ranking and supplies no false-alarm guarantee.

The test averages three seed AP differences with identical equipment multiplicities per draw. There are 4,000 paired draws per panel and 99.75% percentile intervals across 20 comparisons. Each tail has about five draws. Bounds near zero are approximate and conditional on frozen predictions. All five lower bounds against ordinary stacking had to exceed zero for consistent superiority. Two passed.

A secondary check refit the correction for FD003 and FD004, verified all 20 reported differences, and omitted one target engine at a time from scoring. All 100 FD003 omissions retained positive mean differences (.003217 to .003965), as did all 249 FD004 omissions (.001497 to .002466). This tests dependence on one engine. Multiple engines can change together under bootstrap resampling, so these results do not override the FD004 interval.

Run python experiments/exp93.py then python experiments/exp93_check.py with Experiment 57 caches, original datasets and Experiment 92 results. The scripts also verify baseline reproduction and tied-time handling.

[Seed scores](../results/exp93_seeds.csv) · [All contrasts](../results/exp93_tests.csv) · [Engine omissions](../results/exp93_influence.csv)
