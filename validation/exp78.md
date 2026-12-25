# Experiment 78 | Do truck weighting and repeated warning scores help?

## Comparison design

The primary candidate, smooth_balanced_history, changes two aspects of [Experiment 77](exp77.md). Its training weights give a truck the same total influence as other contributing trucks within each binary class. Its alert score is the arithmetic mean of the current and at most two immediately preceding scores for this truck and schedule. Scores reset at vehicle boundaries. On irregularly sampled visits this is a visit-count filter, not a fixed time horizon. It never uses a future visit and requires no extra reading.

For class c with N examples from V trucks, each example from a truck contributing m examples receives weight N/(V × m). This preserves total class weight. A repaired truck can contribute to both classes. The weighting addresses the difference between training on visits and testing on distinct trucks. It can also amplify noise from trucks with few visits.

Compare all eight combinations of equal row versus truck weights, current versus historical features, and raw versus smoothed scores. Current with smoothing still uses earlier model outputs, while the raw current control has no history. All arms use the same 80,479 training examples from the same hard-negative sampling rule. The original two unsmoothed, row-weighted controls must reproduce Experiment 77. The added historical inputs are last observations, time gaps, histogram shares and rates of change. Zeros and counter resets can affect these rates.

## Outcomes and inference

The [SCANIA Component X dataset](https://www.nature.com/articles/s41597-025-04802-6) supplies 9,420 fitting, 7,065 calibration and 7,065 evaluation trucks. At each visit one group is visible in each simulated schedule. Random and time-phase trajectories are replayed separately. The union is a comparison across replays, not a deployable single path. A warning is timely if it occurs in the last 24 time steps strictly before repair. Also record the inclusive result. All 664 repaired trucks remain in the denominator, even without a visit in the warning window.

Each model uses the 51st largest calibration maximum among 6,346 trucks without recorded repair. Each maximum spans every visit under both schedules. Use strict exceedance. Under independent identically distributed negative histories, with a fixed scoring procedure and unchanged follow-up mechanism, the probability over calibration draws of exceeding 1% population risk is bounded by P(Binomial(6346,0.01) ≤ 50) = 0.047063. This is a single-procedure statement and excludes new schedules and arbitrary switching. The outcome is any alert on a truck with no recorded repair during observation. Censoring and dependence among trucks may invalidate a population interpretation.

For the 6,401 negative test trucks report exact one-sided 95% limits and Bonferroni-adjusted upper limits for all eight union risks. Use exact paired two-sided tests of strictly earlier detections against seven controls with Holm adjustment. These corrections apply within this experiment. Repeated use of this fleet in earlier development makes the analysis exploratory. No correction here establishes independent replication.

## Publication assessment

| Existing approach | Relationship to the present experiment |
|---|---|
| [Inverse cluster-size weighting](https://journals.sagepub.com/doi/10.1177/0962280220928572) | Equalizing contributions from clusters of different sizes is established. We apply a class-specific weight after truck-level hard-case selection. |
| [Industrial alarm signal filtering](https://www.mdpi.com/2076-3417/15/2/882) | Smoothing noisy alarm signals has precedents. The present experiment filters classifier scores along each partial observation path. |
| [SCANIA recent-history LightGBM](https://cdn.techscience.press/files/cmc/2026/TSP_CMC-86-3/TSP_CMC_73492/TSP_CMC_73492.pdf) | Recent observations have already been summarized for Component X prediction. Here the classifier sees masked channels and the risk endpoint spans visits and schedules. |
| [Order-statistic calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) | The false-alarm bound uses an existing principle. |

The candidate empirical contribution is isolating the effects of training weights, observed history and repeated warning scores at a common truck-level alarm budget. The targeted search cannot establish priority. The published LightGBM study uses a different task, so its reported scores are not head-to-head evidence. An original algorithm claim would require a more distinctive method. A comparative paper would benefit from a locked replication on a new fleet and a matched implementation of recent-history baselines.

## Reproduction

Use the Experiment 77 environment and SCANIA training data. Run python experiments/exp78.py then python experiments/exp78_check.py. The checker needs only published aggregate files. See [operating points](../results/exp78_results.csv), [paired outcomes](../results/exp78_pairs.csv), [upper bounds](../results/exp78_audit.csv) and [adjusted tests](../results/exp78_tests.csv). Individual truck records are excluded.

## Main results

Both unchanged controls exactly matched Experiment 77. Counts are distinct trucks with strictly earlier alerts on each path. False alarms refer to the union across the two paths. There are 664 repairs and 6,401 trucks without recorded repair.

| Training and inputs | Random | Time phase | Either | False alarms | Pointwise upper, % |
|---|---:|---:|---:|---:|---:|
| Row, current |8|6|9|43|0.865|
| Truck, current |9|9|11|33|0.689|
| Row, history (Experiment 77) |18|17|22|38|0.777|
| Truck, history |9|9|12|41|0.830|
| Row, current, smoothed |7|7|10|49|0.970|
| Truck, current, smoothed |9|9|11|45|0.900|
| Row, history, smoothed |18|18|19|37|0.760|
| Truck, history, smoothed |10|10|13|37|0.760|

Reject the proposed combination. It gave five new warnings and lost 14 compared with Experiment 77. Its net loss of nine detected repairs saved only one false-alarm truck. None of seven paired tests supports superiority after adjustment. The primary candidate and its control also differ in both weighting and smoothing. The factorial arms show that truck weighting alone reduced the history model from 22 to 12 detections and smoothing alone reduced it to 19. These are descriptive contrasts. The false-alarm constraint alone does not determine whether a warning system is useful.

## Exploratory follow-up

After observing the main results, keep row weights and replace averaging across visits with averaging four randomized XGBoost scores at the current visit. Use seeds 7801–7804, 80% row subsampling and 65% column subsampling per tree for current and history models. Each model averages over identical groups at a visit without extra sensing. The original control is independently rerun. This separates current versus history in a matched randomized ensemble. Against Experiment 77 both subsampling and model averaging change together. This follow-up was prompted by the negative result, so reported tests and bounds are descriptive for model selection.

Run python experiments/exp78_ensemble.py followed by python experiments/exp78_ensemble_check.py for the [follow-up results](../results/exp78_ensemble_results.csv), [paired comparisons](../results/exp78_ensemble_pairs.csv) and [ten-model audit](../results/exp78_all.csv). The last table recomputes one-sided upper bounds with 0.05 divided by ten. This accounts for the listed comparisons only, not the full history of adaptive research on this fleet.

| Model | Random | Time phase | Either | False alarms | Upper limit across ten models |
|---|---:|---:|---:|---:|---:|
| Experiment 77 history |18|17|22|38|0.889%|
| Current ensemble |11|10|12|51|1.130%|
| History ensemble |21|16|23|30|0.737%|

The history ensemble flagged 30/6,401 unrepaired trucks (0.469%, pointwise upper limit 0.635%). It warned on 23/664 repaired trucks before repair (3.46%). Among 23 detections, 17 were shared with Experiment 77 and six were new. Five earlier detections were lost (paired p = 1.00). Random inspection gained three detections and time phase lost one. The reduction in false alarms against Experiment 77 also remains uncertain (paired p = 0.152).

Against the current-reading ensemble, the history ensemble improved detection counts on both schedules. The union difference of 11 includes 22 gains and 11 losses (p = 0.080). It raised 21 fewer false-alarm trucks (nominal p = 0.0086). This secondary comparison is hypothesis-generating. Only one repaired truck was detected by both ensembles. That limited overlap merits external evaluation of complementary warnings with fresh calibration before combining decisions.

**Recommendation.** Keep Experiment 77 as the reference and carry the randomized history ensemble forward as an exploratory alternative. No model here is ready for operational use. The history ensemble missed 641 of 664 repairs across both replays. No consistent superiority over Experiment 77 or original algorithm has been established. The strongest paper result is the controlled evidence that redistributing training weight, smoothing across visits and averaging at a visit produce different detection trade-offs even when alarm calibration is identical.
