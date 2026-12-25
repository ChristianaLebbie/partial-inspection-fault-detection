# Experiment 77 | Does access to earlier measurements improve detection?

## Evidence for history in sensor selection

A matched replay of [Experiment 71](exp71.md) varied access to history in the AI4I decision about whether and where to inspect next. The two policies share the current detector, final detector, schedules, fitting data, targets, model settings and calibration procedure. They recalibrate separately because their purchases differ. The effect includes any resulting differences in timing, sensor choice, spending and cutoff. It is not an estimate at exactly equal expenditure.

| History minus current only | Random, simultaneous 95% interval | Rotating, simultaneous 95% interval |
|---|---:|---:|
| Overall recall, percentage points |+5.17 [1.09, 9.26]|+4.83 [1.41, 8.25]|
| Hidden recall, percentage points |+7.02 [0.71, 13.33]|+6.46 [1.35, 11.57]|
| Visible recall, percentage points |+2.03 [−0.39, 4.45]|+2.73 [0.33, 5.14]|
| False alarms per 100 negatives |+0.019 [−0.081, 0.118]|−0.023 [−0.109, 0.063]|
| Extra readings per visit |+0.008 [−0.040, 0.056]|−0.036 [−0.081, 0.010]|

**Supported claim.** In this benchmark, allowing the acquisition policy to use past observations improved overall and hidden recall under both schedules. The visible-recall lower bounds exceed the proposed minus-one-point margin against this specific current-only policy. This does not establish superiority over routine cheapest acquisition, an unchanged false-alarm rate or protection across equipment types.

All 250 AI4I fold-by-arm counts were checked against Experiment 71. Resample the 120 benchmark system IDs with replacement 10,000 times, pairing both policies and both schedules across five seeds in each draw. Compute differences of ratios per seed, average them equally and use the 95th percentile of the largest absolute standardized deviation across all ten effects. These approximate intervals condition on fitted models and the benchmark grouping. The same cases appear across seeds. This is retrospective evidence chosen after reviewing earlier experiments. The intervals cannot correct for that selection, retraining variability or population shift. AI4I is not a new independent fleet.

## SCANIA sensitivity experiment

Use the [Experiment 76](exp76.md) split of the [SCANIA Component X dataset](https://www.nature.com/articles/s41597-025-04802-6). Keep all positive training examples and the original 6% negative subsample. Fit the current-only baseline first. For each eligible fitting truck without recorded repair and each schedule, select the highest scoring unused negative visit. Compare with a random unused visit from exactly the same truck and schedule. Both augmented sets have 80,479 training examples, including 17,062 additions. No calibration or test examples enter mining.

The candidate hard_history adds earlier group totals, measurement ages, last bin shares and changes per elapsed time to the masked current observation. hard_current uses the identical augmented rows without those history inputs. sample_history and sample_current use the random additions. history76 and current76 reproduce the original controls. Changes in counters can reflect resets. All fitting examples are retrospective, and hard cases are selected on fitting trucks rather than an external population.

For each fixed model, take each calibration truck's maximum across its visits and both separately simulated schedule paths. Use strict exceedance of the 51st largest of 6,346 negative maxima. Under independent identically distributed negative truck histories and fixed scoring and scheduling mechanisms, the probability over calibration draws that the population risk of any false alarm exceeds 1% is bounded by the binomial lower tail P(Binomial(6346, 0.01) ≤ 50) = 0.047063. Calibration is per model. This does not certify whichever model is selected after evaluating many, arbitrary new schedules, correlated fleets or different follow-up horizons. Held-out exact upper limits are pointwise checks. Reuse of earlier SCANIA splits makes these development results.

### Held-out results

Each column of detections counts repaired trucks with an alert in the final 24 time steps. All detections also occurred strictly before repair. Either is the union across the two replays, not a single operating schedule. Denominators are 664 repaired and 6,401 without recorded repair.

| Model | Random | Time phase | Either | False alarms, either | Upper 95% |
|---|---:|---:|---:|---:|---:|
| Original current |10|11|11|52|1.022%|
| Original history |13|12|17|37|0.760%|
| Hard current |8|6|9|43|0.865%|
| Hard history |18|17|22|38|0.777%|
| Random additions, current |7|9|9|40|0.813%|
| Random additions, history |19|13|20|40|0.813%|

The hard-history candidate detected 3.31% and flagged 0.594% of negative trucks. It missed 642 repairs, so it is unsuitable for deployment. Against hard current the paired breakdown was 20 candidate-only, seven current-only, two both and 635 neither. The exact two-sided discordant-pair test gives p = 0.0192 for either schedule. It is exploratory. Correcting for just the five union detection comparisons by Bonferroni gives p = 0.0958. The corresponding unadjusted random and time-phase comparisons gave p = 0.0639 and 0.0266. The evidence favors history for this setup, without confirmatory superiority across models.

Against Experiment 76 history there were 17 gains and 12 losses (p = 0.458). Against random negative additions, seven gains and five losses (p = 0.774). The experiment cannot establish an incremental benefit from mining hard cases. The historical information has stronger support than the sampling strategy. AI4I tests history in the acquisition decision while SCANIA tests history in the warning classifier. Do not pool their effects.

## Originality and claim boundary

[Hard example mining](https://arxiv.org/abs/1604.03540), [SCANIA trend features](https://file.techscience.com/files/onlinefirst/2025/12.9/TSP_CMC_73492/TSP_CMC_73492.pdf) and [order-statistic false-alarm calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) are existing techniques. The potential empirical contribution is isolating which use of history helps under partial observation. The analysis separates purchase decisions from diagnostic scores, holds challenging training cases fixed for the SCANIA history comparison, and measures how many earlier warnings are lost as well as gained. This targeted review does not verify first publication of that combination.

**Suggested research claim.** On AI4I, adding history to the inspection decision improved hidden recall under both simulated schedules. In the SCANIA replay, access to history yielded more early warnings than the matched current-only model at a common truck-level false-alarm budget. Absolute sensitivity remained low, and the added value of hard negative sampling was uncertain.

A confirmatory test would lock one comparison, one deployment schedule and minimum useful sensitivity before evaluation on a new fleet. Report time to repair, truck-level false alarms, lost detections and uncertainty. Do not select a model on the confirmation fleet.

## Reproduction

Use the Experiment 76 environment and SCANIA files for python experiments/exp77.py. Use the Experiment 71 AI4I environment for python experiments/exp77_ai4i.py. Run python experiments/exp77_check.py to verify the aggregate tables against earlier experiments without raw data. See [truck results](../results/exp77_results.csv), [paired outcomes](../results/exp77_pairs.csv) and [AI4I intervals](../results/exp77_ai4i.csv). No individual vehicle records are included.
