# Experiment 91 — What improved fault ranking under partial inspection?

## Chapter 6 finding

On 2,121 SCANIA trucks, retaining all three experts and combining recent scores from distinct inspection groups increased mean average precision (AP) from 0.037895 to 0.039724, a 4.83% relative increase over ordinary stacking. All three seeds improved. A matched control that retained repeated groups scored 0.040056 and exceeded the filtered score in every seed. Thus temporal averaging alone sufficed to produce the observed improvement over ordinary stacking. The experiment provides no reliable evidence of an additional gain from excluding repeated groups. Across the four engine benchmarks, the direction of change varied and all adjusted intervals against ordinary stacking included zero.

## Why SELECT lost

SELECT used inner validation to choose between two inspection-aware stacks. IA_CH uses current and historical experts. IA_CHS adds the sequence expert (GRU). STACK_CHS uses all three without inspection interactions. For each seed, the pooled AP gap equals (SELECT − IA_CHS) + (IA_CHS − STACK_CHS). The first term isolates the observed cost of switching and the second captures the remaining difference. These are accounting identities on fixed predictions. They cannot distinguish calibration effects between folds from changes in ranking within folds.

| Data | Folds dropping GRU | Switching | Remaining difference | SELECT | Ordinary | Filtered | Unfiltered |
|---|---:|---:|---:|---:|---:|---:|---:|
| AI4I | 15/50 | −0.000666 | −0.000050 | .596325 | .597041 | .597041 | .597041 |
| FD001 | 1/15 | −0.001636 | −0.000172 | .970309 | .972117 | .972160 | .972155 |
| FD002 | 0/15 | 0 | −0.000063 | .967891 | .967954 | .968144 | .968081 |
| FD003 | 2/15 | −0.002962 | −0.000142 | .965222 | .968326 | .968142 | .967947 |
| FD004 | 0/15 | 0 | +0.000131 | .954084 | .953954 | .953394 | .952851 |
| SCANIA | 10/15 | +0.000759 | −0.000220 | .038434 | .037895 | .039724 | .040056 |

On FD003 switching accounts for 95.4% of the shortfall, and on FD001 it accounts for 90.5%. On SCANIA switching helped, and original SELECT already exceeded ordinary stacking on average. Retaining all three experts alone would have lowered SCANIA AP to .037675. This motivates testing score aggregation separately from expert selection.

## Controlled redesign

The [protocol](exp91_protocol.md) was committed before calculating the redesigned scores. Experiment 57 informed the design. Its stored predictions cover 25 dataset–seed combinations and 125 grouped outer folds. Each fold's SELECT output matched the chosen expert stack exactly. We checked disjoint training and evaluation groups and reproduced the published Experiment 57 SELECT means.

For persistent endpoints, start with current ordinary stack log odds at weight one. Among the last four strictly earlier observations of the same machine, retain the most recent of each group other than the current group. A retained observation at lag j receives weight 0.7^j. Divide by total retained weight. The control keeps every lag with the same weights. Both use only available scores. AI4I retains the instantaneous baseline by design. This replaces the SELECT decision rule without refitting experts.

### SCANIA uncertainty

Resample trucks with replacement using identical multiplicities across methods and seeds. Compute AP per seed and average pairwise differences. The planned 2,000 draws use 99.5% percentile intervals for ten comparisons at family level 5%. A second random stream with 10,000 draws checks tail precision on the same trucks.

| AP contrast | Difference | Planned interval | Precision check |
|---|---:|---:|---:|
| Filtered − ordinary | +.001830 | [.000349, .005552] | [.000399, .005844] |
| Filtered − unfiltered | −.000332 | [−.002009, .000360] | [−.002123, .000343] |
| Unfiltered − ordinary | +.002162 | Exploratory | [.000309, .007657] |

The additional contrast is descriptive and outside the planned family. Intervals condition on fitted predictions. Repeated seeds share trucks. Increasing the draw count does not create independent data. AP measures ranking. No inference about sensitivity at a 1% false-alarm limit follows from this result.

## Originality assessment

[Wolpert's stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1) establishes learned combination of predictors. [Real-Time Fault Detection in Robotic Manufacturing](https://www.sciencedirect.com/science/article/pii/S2666351125000300) already applies exponential averaging to class probabilities for fault monitoring. Neither basic operation supports a first-use claim.

The specific hypothesis here is that repeated inspections overrepresent a sensor group, so keeping one recent score per distinct alternative group should improve ranking. The matched control directly removes that restriction. Its higher SCANIA point estimate and the interval spanning zero prevent attributing the gain to this mechanism. This focused comparison cannot establish priority across the literature.

The strongest contribution supported here is an empirical diagnosis of when validation-based expert removal hurts and a controlled separation of temporal averaging from group selection. For SCANIA, prefer the simpler smoother on present evidence. A claim of an original, superior selection algorithm would require a distinct mechanism with incremental value over that control on untouched equipment. The current results do not support that claim.

## Reproduction

From the repository root with the original local datasets and Experiment 57 prediction caches, run `python experiments/exp91.py` then `python experiments/exp91_check.py`. The second script checks time ties, machine boundaries, repeated groups, weighted AP against scikit-learn, fold totals and the AP decomposition before repeating SCANIA uncertainty estimation. Raw truck records and prediction caches are excluded from this release.

[Seed results](../results/exp91_seeds.csv) · [Summary](../results/exp91_summary.csv) · [All planned intervals](../results/exp91_intervals.csv) · [Precision check](../results/exp91_precision.csv)
