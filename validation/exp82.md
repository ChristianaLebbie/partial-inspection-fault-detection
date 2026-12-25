# Experiment 82 | Train on the truck-level warning objective

## Target

Beat [Experiment 81](exp81.md) on the same 664 repaired trucks. Require at least 36 distinct warnings in the 24-step interval strictly before repair. Report the risk of ever raising a warning on a truck with no recorded repair across both preassigned inspection schedules. The observed 1% requirement permits at most 64 of 6,401 negative trucks. For stronger evidence, check whether the adjusted one-sided upper confidence limit is also below 1%. Retain paired gains and losses.

## Design

Use the original [SCANIA Component X training data](https://www.nature.com/articles/s41597-025-04802-6), 9,420 fitting trucks, 7,065 calibration trucks and 7,065 test trucks. The [Experiment 81 split](../experiments/exp81.py) and simulated group schedules are unchanged. The primary partial model sees one group at each visit. The full-access diagnostic supplies all three groups while retaining the assigned schedule as metadata. It uses separate training and calibration, and incurs a different sensing cost. This diagnostic is a comparison within one architecture, not an upper bound on possible performance.

A gated recurrent unit (GRU) processes 107 visit features including time since observation, observed totals and histogram summaries, changes per unit time and observation indicators. Only acquired measurements enter the state. Features are standardized from a subsample of fitting visits, with categorical specification inputs using the fitting vocabulary. A synthetic replacement of unmeasured values and a truncated sequence check on the first chunk test masking and temporal order. There is no future repair date input at prediction time.

Hold initialization, batches, architecture, optimizer and 12 epochs constant. Alternate scheduled histories across training epochs. The visits model uses visit-level binary cross entropy with positive weight 18. The truck model adds a term to penalize the maximum logit over each unrepaired trajectory and reward the maximum logit in each available positive window. If B is batch size and f is softplus, add 0.45 times [sum of f(negative peaks) plus 9 times the sum of f(negative of positive peaks)] divided by B. Repaired trucks without a visit in the window count as missed in evaluation. Whole-history maxima are used for training loss and retrospective evaluation only. Scores at a given visit are causal.

## Risk control and comparisons

For a fixed classifier take the maximum score across visits and both schedules for each negative calibration truck. Use strict exceedance of the 51st highest of 6,346 maxima. For independent negative histories drawn from the same population, the probability over calibration draws that the population risk exceeds 1% is bounded by P(Binomial(6346,0.01) ≤ 50) = 0.047063. This is a per-rule statement. It cannot cover fleet dependence, changes in follow-up, new schedules, selecting a model after testing or arbitrary operator intervention.

The joint rules take maxima across model scores before calibrating once. The supplemental rules retain Experiment 81 alerts and add a GRU alarm if its score exceeds the 11th, 31st or 51st highest calibration maximum. These unions do not inherit a joint calibration guarantee. The union of random and time-phase replays counts each truck once. It is not a single inspection path.

Report exact one-sided upper limits for individual test risks and Bonferroni-adjusted limits across 18 union risks. Apply Holm correction to 17 exact two-sided paired tests of early detections against Experiment 81. The visit-versus-truck comparison is a separate exploratory mechanism check. A warning six or more steps before repair is also recorded. Reusing the same fleet limits confirmatory claims, regardless of within-experiment adjustment.

## Publication assessment

[TimeMIL](https://proceedings.mlr.press/v235/chen24af.html) studies time series as collections of informative instances. [Industrial multi-instance failure detection](https://www.sciencedirect.com/science/article/pii/S1474034626007718) applies related ideas in predictive maintenance. [Earlier project work](../experiments/exp56_scania_gru_grid.py) already trained recurrent models on this fleet. [Neyman–Pearson classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) supplies the order-statistic calibration principle. No claim to invent these techniques is justified.

The empirical question is whether matching the loss to one timely warning per truck improves detection after calibrating for one false alarm anywhere on a negative trajectory. The matched full-access control tests whether reducing sensor coverage or the warning objective better explains poor sensitivity. A targeted review cannot establish methodological priority. Independent replication, a direct competing implementation, and a prespecified operational minimum recall would be needed for stronger claims.

## Reproduction

Use the Experiment 81 environment plus CPU PyTorch. Run python experiments/exp82.py and repeat with --full. Run python experiments/exp82_eval.py using the local Experiment 81 cache generated by its training script. Run python experiments/exp82_check.py to verify aggregate outputs independently of the local vehicle caches. [Counts](../results/exp82_results.csv) · [Paired tables](../results/exp82_pairs.csv) · [Risk audit](../results/exp82_audit.csv) · [Adjusted tests](../results/exp82_tests.csv). Individual truck records and caches are excluded from GitHub.

## Findings and decision

| Rule | Random | Time phase | Either / 664 | Lead ≥6 | FP / 6,401 | Observed FP rate | Adjusted upper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Experiment 81 |31|26|35|30|55|0.859%|1.232%|
| Partial, visits |7|9|10|8|40|0.625%|0.951%|
| Partial, truck loss |17|19|23|21|46|0.719%|1.064%|
| Full, visits |17|17|17|9|40|0.625%|0.951%|
| Full, truck loss |30|32|32|23|36|0.562%|0.875%|
| Experiment 81 plus truck, k=10 |32|27|37|32|59|0.922%|1.305%|
| Experiment 81 plus truck, k=30 |40|35|46|40|72|1.125%|1.542%|
| Experiment 81 plus truck, k=50 |46|42|55|48|97|1.515%|1.990%|

**No tested improvement cleared all three requirements.** The k=10 supplement uses the 11th largest calibration peak of the truck GRU. It gained two warnings with four more negative trucks flagged and no baseline alarm removed. Sensitivity rose from 5.27% to 5.57%. Both added warnings met the six-step lead requirement in the union count. The paired p value was 0.50 (Holm 1.00). The one-sided pointwise risk limit was 1.144%. Even before multiplicity adjustment it exceeds the target. The OR rule does not inherit the 1% calibration theorem. Of 664 repairs, 627 still received no timely warning.

The larger k=30 and k=50 supplements improved counts with Holm-adjusted p values 0.0127 and 0.0000324. Both violate even the observed alarm constraint. A nested extra rule can only add alarms, so these tests do not show better discrimination at equal risk. The shared-threshold GRU and tree combinations found at most 23 repairs. The largest partial-inspection count clearing the 18-rule upper limit was 31 from Experiment 80, below the requested 36.

### What improved and what still limits detection

The matched partial truck loss gained 15 early detections and lost two against visit training (23 versus 10, exact paired p = 0.00235). Full access gained 16 and lost one under the same loss comparison (32 versus 17, p = 0.000275). Both comparisons remain below 0.01 with a two-comparison Bonferroni adjustment considered in isolation. They are secondary analyses on reused data. They support testing the objective further, not superiority to Experiment 81.

Full versus partial under truck training gained 22 and lost 13 (p = 0.175). The nine additional detections are descriptive. Only ten detections were common to both, and even the full-access model missed 632 repairs. These results cannot distinguish weak sensor information from model limitations, maintenance decisions or censoring. The all-sensor result is a diagnostic, not a field-ready policy.

**Defensible paper claim.** Changing the training objective improved early-warning sensitivity relative to the same recurrent architecture trained per visit under both observation regimes. Adding more alarms to the strongest prior rule did not establish a sensitivity improvement at a certified 1% risk limit. Before making a stronger claim, lock the truck objective and reference, specify minimum practical recall and lead time, and evaluate on unseen operators with independently verified failure times. No claim of publication priority is made.
