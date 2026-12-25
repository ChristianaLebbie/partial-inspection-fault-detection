# Experiment 76 | Earlier warnings under a truck-level alarm budget

**Decision.** The history model improved observed detection on both partial inspection schedules. Recall is still too low to recommend deployment. The evidence supports a conditional false-alarm bound for the specified schedules. It cannot establish that using history alone caused the gain.

## Design and controls

Use [SCANIA Component X](https://www.nature.com/articles/s41597-025-04802-6) and the [Experiment 75 split](exp75.md). Of 23,550 trucks, 9,420 were assigned to fitting, 7,065 to calibration and 7,065 to evaluation. Each evaluation visit reveals only one preassigned sensor group. Random draws use seed 75002. Time phase uses floor(time step) modulo three. The two histories are simulated separately. Each model uses the same visits as its controls. Data are sorted within vehicle, read in complete vehicle blocks and checked for strictly increasing times.

* exp75 reproduces the three original group-specific models and their joint all-group threshold. Its results here use the two partial schedules, so the union of their detections can differ from full access.
* matched75 reuses exactly those scores and recalibrates over the two schedules only. This diagnostic was added after the first replay to isolate the effect of narrowing calibration.
* current pools the masked current channels, group index and time across both schedules. Keep all fitting visits in the repair window and independently sample 6% of other visits for each schedule. The resulting 63,417 schedule observations include 10,196 positive examples, with repeated truck observations. These are not counts of distinct failures. Scores after sampling are ranking scores, not calibrated failure probabilities.
* history uses the same fitting examples, learner, parameters and masked current inputs as current. Add time since each group's previous acquisition, last totals for 14 variables, and signed total differences and absolute bin changes per elapsed time when a group is observed again. No previous acquisition means missing history. Deltas may reflect resets of cumulative counters. No repair time or future measurement is an input.

All new models use 180 depth-five XGBoost trees and learning rate 0.06. Scoring is retrospective. Neither schedule requires an unobserved sensor at prediction time.

## What the guarantee covers

For a truck with no recorded in-study repair, define its score as the largest score over all visits under both schedule replays. On 6,346 such calibration trucks use the 51st largest maximum, with strict exceedance. For a fixed trained model and independent negative truck histories drawn from the same population, including the schedule mechanism and observation horizon, the chance over calibration samples that the population probability of any alarm exceeds 1% is at most P(Binomial(6346, 0.01) ≤ 50) = 0.047063. This follows from the [order-statistic argument in Experiment 75](exp75.md). Dependence among observations within a truck is allowed.

The guarantee covers the union of these two trajectories and either one individually. A schedule that switches between them can generate a new history and is outside the bound. The all-subset coverage of the original current-only score does not automatically extend to history. There is no claim of simultaneous coverage across fitted models, different fleets, correlated operators, arbitrary follow-up lengths or repeated choices after observing test outcomes. Reuse of the fleet and earlier results makes this a development analysis. A fresh locked evaluation is needed.

## Matched findings

All counts below use the same 664 repaired trucks and 6,401 unrepaired trucks. Detection requires an alert within 24 time steps up to and including repair. A separate strict check excludes alerts at repair time. The union counts distinct trucks alerted in either replay, not a single deployable schedule. Trucks without a window reading remain in the denominator.

| Model | Random detections | Time-phase detections | Either | False alarms, either | Upper 95% for false alarms |
|---|---:|---:|---:|---:|---:|
| Original 75 |6|3|6|28|0.599%|
| Matched 75 |7|5|7|42|0.848%|
| Retrained current |10|11|11|52|1.022%|
| History |13|12|17|37|0.760%|

History recorded 27 and 23 false-alarm trucks on the two schedules, respectively. The union rate was 37/6,401 (0.578%). The pointwise one-sided exact 95% upper limit is a held-out check distinct from the calibration bound. All 17 detected repairs had an alert strictly before repair. This does not establish a useful maintenance lead time. **647 of 664 repaired trucks still had no such warning under either replay.**

Against the retrained current model, 12 repaired trucks were detected only with history, six only with current and five by both. The exact paired two-sided test gives p = 0.238. Against the original partial replays the net gain was 11 but five previously detected trucks were lost. Results are exploratory with multiple correlated comparisons. Report paired losses alongside net gains. No claim of uniform protection or causal superiority follows.

## Originality assessment

| Relevant work | What it already establishes | Narrower question tested here |
|---|---|---|
| [Two-stage LightGBM for Component X](https://file.techscience.com/files/onlinefirst/2025/12.9/TSP_CMC_73492/TSP_CMC_73492.pdf) | Recent operating trends for SCANIA failure prediction | Does history of actually acquired groups add warnings when current information and training examples are held fixed? |
| [Neyman–Pearson classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) | High-probability control with calibration order statistics | Can a single truck budget cover two separately simulated histories? |
| [Trajectory-level calibration](https://link.springer.com/chapter/10.1007/978-3-031-71162-6_20) | Maximum discrepancy over trajectories | How does the coverage scope change when the acquisition path changes future features? |

The strongest contribution is the matched evaluation and the distinction between current-only and history-dependent schedule coverage. Neither lag features nor maximum-score calibration should be presented as a new invention. The targeted review is not an exhaustive priority search. An independent fleet with a locked schedule, minimum recall, warning horizon and matched prior implementations would be needed for stronger publication claims.

## Reproduce

Use the Experiment 75 environment and SCANIA training CSVs. Run python experiments/exp76.py and python experiments/exp76_check.py. The latter works on [summary counts](../results/exp76_results.csv), [paired tables](../results/exp76_pairs.csv) and the published Experiment 75 aggregates. No vehicle records are included.
