# Experiment 79 | Can two warning models share a truck-level alarm budget?

## Question and method

The [Experiment 78 paired results](../results/exp78_ensemble_pairs.csv) show that only one repaired truck was detected by both ensembles across the two replays. That finding motivated an exploratory test of score fusion. The primary rule takes the larger of the current and historical scores at the same visit. A secondary comparison uses the smaller score (agreement), the mean and weighted averages that give 75% or 90% weight to history. These weights combine model outputs rather than calibrated repair probabilities. None requires another sensor reading.

Use the same [SCANIA Component X data](https://www.nature.com/articles/s41597-025-04802-6) and split as [Experiment 78](exp78.md). Refit four randomized classifiers per ensemble and one original Experiment 77 reference. The current and historical models see the same partial inspection. Only previously acquired channels enter historical features. Training uses 80,479 schedule observations including difficult negatives selected on fitting trucks. The fusion rules do not use any new fitting labels. This is a secondary analysis of reused data.

## Calibration and inference

For each candidate, combine scores first, then compute one maximum per truck over visits and both separately replayed schedules. Use strict exceedance of the 51st largest maximum among 6,346 calibration trucks without recorded repair. For the primary maximum rule this is also the maximum over the two models. For the averages, combine scores at the same visit before taking maxima. Averaging separate trajectory maxima would incorrectly combine information from different visits.

For a fixed procedure under independent, identically distributed negative truck histories, the probability over calibration samples of exceeding a 1% population risk of any alarm is at most P(Binomial(6346, 0.01) ≤ 50) = 0.047063. See [the order-statistic argument](exp75.md). This covers the two specified paths and their union. A new schedule can generate different histories. Fleet clustering, changes in follow-up and choosing a procedure after inspecting test outcomes limit this interpretation. A truck without a recorded repair may be censored.

The diagnostic unadjusted union accepts either model's separately calibrated flag without recalibration. It lacks the shared calibration guarantee. Of 664 repaired trucks, 23 had a historical warning and 12 had a current warning, with one overlap. Of 6,401 negative trucks, 30 and 51 were respectively flagged, with 11 overlaps. The resulting union of 34 warnings and 70 false alarms illustrates why apparent complementarity is insufficient.

Report strict warnings within 24 time steps before repair. A separate inclusive endpoint allows detection at repair. All repaired trucks count, including those with no observation in the window. Either is a union of simulated paths, not the outcome of one deployment schedule. Negative risk counts trucks with at least one alarm during observed follow-up. Pointwise upper limits use exact one-sided 95% intervals. A second set of upper limits uses Bonferroni adjustment for nine reported union risks, including the diagnostic. Exact paired two-sided tests use Holm correction across the five combinations and three calibrated reference models for the strict union endpoint. These adjustments do not eliminate earlier reuse of the fleet.

## Originality assessment

[Classifier combination rules](https://people.sabanciuniv.edu/~berrin/cs512/reading/kittler-combining.pdf) precede this study. [Recent-history prediction on SCANIA](https://cdn.techscience.press/files/cmc/2026/TSP_CMC_73492/TSP_CMC_73492.pdf) already uses temporal summaries. [Order-statistic false-alarm control](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) is an established procedure. The [IDA industrial challenge](https://ida2024.blogs.dsv.su.se/industrial-challenge/) has a different evaluation setup, so published challenge scores do not establish a direct comparison.

The candidate contribution is an empirical test of how much of the apparent benefit from complementary warnings survives a common budget for models, visits and inspection paths. Separate that finding from invention of a new fusion algorithm. Priority remains unverified. Confirmation would require locking the rule and an operationally useful minimum sensitivity before evaluating a new fleet with known follow-up and operator clustering.

## Reproduction

From the project root with the Experiment 78 environment and local SCANIA CSVs, run python experiments/exp79.py and python experiments/exp79_check.py. The latter uses aggregate files only. It checks that all three controls reproduce Experiment 78, reconstructs the unadjusted union from prior overlaps and verifies 27 operating points and 180 paired comparisons. See [raw counts](../results/exp79_results.csv), [paired tables](../results/exp79_pairs.csv), [risk audit](../results/exp79_audit.csv) and [adjusted tests](../results/exp79_tests.csv). Vehicle records and model files are not published.

## Results and decision

**Keep the jointly calibrated maximum for independent evaluation.** Its cutoff was 0.53795236. It warned on 26 of 664 repaired trucks (3.92%) before repair across the two replays, versus 23 (3.46%) for history alone. It missed 638. This is too little sensitivity for deployment.

| Rule | Random | Time phase | Either | False-alarm trucks / 6,401 | Adjusted upper limit |
|---|---:|---:|---:|---:|---:|
| Experiment 77 reference |18|17|22|38|0.884%|
| Current ensemble |11|10|12|51|1.125%|
| History ensemble |21|16|23|30|0.732%|
| Joint maximum |23|19|26|34|0.809%|
| Equal mean |18|15|21|33|0.790%|
| 75% history |19|16|23|29|0.713%|
| 90% history |21|16|23|33|0.790%|
| Minimum |16|16|21|45|1.014%|
| Unadjusted union |32|25|34|70|1.469%|

The maximum gave the highest warning count among jointly calibrated approaches under each schedule. Its false-alarm rate was 0.531% with pointwise upper limit 0.707%. The 75% history blend produced fewer false alarms and fewer detections. Compared with accepting either separately calibrated flag, joint calibration eliminated 36 false-alarm trucks and eight warning detections. Only three of the eleven potential extra detections over history alone survived calibration.

Against the history ensemble the maximum gained three and lost one on random inspection, gained three and lost none on time phase, and gained three and lost none in the union. Preservation in the union is an empirical result only. The union comparison had paired p = 0.25, Holm-adjusted p = 1.00. Against current only, 22 gains and eight losses gave p = 0.0161 and adjusted p = 0.242. No adjusted comparison established superiority. The strongest defensible result is that score combination increased the observed early-warning count on both paths within the alarm budget, while most apparent complementarity disappeared after joint calibration.
