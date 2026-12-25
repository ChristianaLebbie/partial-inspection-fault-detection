# Experiment 80 | Can recent sensor changes improve early warning?

## Decision criteria

The benchmark is [Experiment 79](exp79.md), which warned on 26 of 664 repaired trucks across the two simulated inspection paths. An improvement beyond 3.92% requires at least 27 distinct repairs detected strictly before the event. Check the count on each path as well. The primary candidate combines recent sensor changes with visit timing and truck specifications. The main comparator takes the larger of the two original ensemble scores at each visit.

The false-alarm target is a probability of at most 1% that a truck without recorded repair receives any alert during its observed history. Report both the observed rate and the one-sided exact upper confidence limit. The eight-model audit also reports simultaneous upper limits with the 5% error probability divided by eight. A point estimate alone does not certify the target.

## What changes at a visit

One sensor group is visible on each path. The existing historical model includes elapsed time, group totals, last bin shares and changes upon reacquisition. The new features retain the last completed change for a group even on visits when another group is measured. No reading is inferred between visits.

For the latest two observed vectors of a variable, compute absolute bin movement per elapsed time, the ratio of that rate to one plus the absolute latest total magnitude divided by vehicle time (floored at 0.01), and the smallest signed bin change. For multibin variables add the largest signed share and the bin-index-weighted sum of signed shares. Shares divide changes by one plus total absolute movement. Use missing values until both observations exist. A counter reset can resemble degradation. The features describe measured changes and do not identify their cause.

The context block includes the number of earlier visits, elapsed time since the first visit and elapsed times over one, two, four and eight prior visits. Encode specification categories using the fitting fleet only. Availability of specifications is assumed. Visit timing may reflect maintenance practice, so an external validation should check whether that signal survives a change of operator.

| Arm | Model inputs or score rule |
|---|---|
| current | Time, inspection group and current observed channels |
| history | Experiment 79 historical inputs |
| exp79 | Maximum of current and history at the same visit |
| dynamics | History plus 54 latest-change features |
| context | History plus visit timing and specifications |
| combined | History plus both added blocks |
| mix | Equal weight on combined and exp79 scores |
| union_score | Maximum of combined and exp79 before calibration |

The five fitted models each average four randomized XGBoost models. Hold training rows, group assignments, seeds, settings and outcome definition constant. The three score combinations reuse these models. The hard negatives are selected from fitting trucks only. The simulation uses existing sensor groups and charges no incremental sensor reading for computed features.

## Fleet, follow-up and inference

Use the [SCANIA Component X fleet](https://www.nature.com/articles/s41597-025-04802-6) and the same 9,420 fitting, 7,065 calibration and 7,065 evaluation trucks as Experiments 75–79. Each path replays a random group or a group determined by the integer part of time modulo three. The union counts a truck once if either replay warns. It is not a deployed schedule. The primary sensitivity numerator counts warnings strictly before repair and at most 24 time steps earlier. The denominator retains all 664 repaired trucks. A secondary endpoint requires six to 24 time steps of lead time. These anonymized units are not calendar days.

For each fixed model, take the maximum over all visits on both simulated paths for each of 6,346 calibration trucks with no recorded repair. The cutoff is the 51st largest maximum. Use strict exceedance. Under independent identically distributed negative histories with unchanged observation and scheduling mechanisms, the probability over calibration draws that the population false-alarm risk exceeds 1% is bounded by P(Binomial(6346, 0.01) ≤ 50) = 0.047063. See the [order-statistic argument](exp75.md). This does not imply simultaneous calibration guarantees after model selection. Unrecorded repairs, fleet clustering, operator changes and new inspection schedules can invalidate transfer.

Compute exact two-sided paired tests using discordant trucks. Apply Holm correction across 15 comparisons of the five new candidates against current, history and exp79 on the primary union endpoint. Other paired outcomes are descriptive. The fleet has been reused for development, so the correction alone cannot make this an independent confirmation.

## Prior work and publication boundary

[The dataset authors](https://www.nature.com/articles/s41597-025-04802-6) document counter and histogram structure, specifications and possible resets. [The two-stage LightGBM study](https://doi.org/10.32604/cmc.2025.073492) summarizes recent SCANIA readings. [Classifier combination](https://people.sabanciuniv.edu/~berrin/cs512/reading/kittler-combining.pdf) and [order-statistic false-alarm control](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) are established. The [IDA challenge](https://ida2024.blogs.dsv.su.se/industrial-challenge/) has different evaluation conditions and cannot supply a matched benchmark from its leaderboard.

The empirical question is whether the last completed change from intermittently measured channels adds value beyond visit timing and vehicle context, when one alarm budget covers all visits on two paths. The design separates these effects and measures gains and losses at both warning horizons. It does not establish first publication of these features or a novel statistical guarantee. A publication claim needs a locked independent fleet, matched recent-history implementations and an operationally meaningful sensitivity criterion.

## Reproduction

Use the Experiment 79 Python environment and SCANIA training CSVs. Run python experiments/exp80_feature_check.py for synthetic checks of masking, temporal order, vehicle boundaries and change rates. Run python experiments/exp80.py to regenerate [counts](../results/exp80_results.csv) and [paired comparisons](../results/exp80_pairs.csv). Run python experiments/exp80_check.py to verify the Experiment 79 controls and generate [risk bounds](../results/exp80_audit.csv) and [adjusted tests](../results/exp80_tests.csv) from aggregate files. No vehicle records are published.

## Results

The three reference arms reproduced Experiment 79 exactly. All 24 operating points and 420 paired comparisons passed arithmetic checks. All repair counts in the table are strictly before the event. The upper limits cover the eight original union risks.

| Rule | Random | Time phase | Either | Six or more steps | False alarms / 6,401 | Adjusted upper, % |
|---|---:|---:|---:|---:|---:|---:|
| Current |11|10|12|12|51|1.119|
| History |21|16|23|21|30|0.728|
| Experiment 79 |23|19|26|22|34|0.804|
| Dynamics |16|13|21|16|37|0.860|
| Context |16|16|20|16|31|0.747|
| Combined |17|15|20|16|31|0.747|
| Mix |20|17|25|22|31|0.747|
| Union score |19|18|25|19|33|0.785|

**Reject replacement of Experiment 79.** None of the five new shared-threshold procedures reached 27. Combined gained eight warnings but lost 14 against Experiment 79 (unadjusted p = 0.286). None of the 15 adjusted comparisons showed superiority. Adding the measured dynamics to context did not improve the union detection count.

## Exploratory extension after seeing these results

Retain each original Experiment 79 alert and also accept an independently thresholded second model's alert. This differs from recalibrating the maximum score as a single model. The decisions are reconstructed exactly from overlaps in the paired tables. No new thresholds were fitted. Run python experiments/exp80_additive.py for the [15 schedule and rule combinations](../results/exp80_additive.csv).

| Added rule | Random | Time phase | Either | Six or more steps | False alarms | Upper bound adjusted for 13 union rules |
|---|---:|---:|---:|---:|---:|---:|
| Combined |31|24|34|28|47|1.068%|
| Context |27|23|31|27|40|0.937%|
| Dynamics |29|22|32|25|48|1.087%|
| Mix |30|21|31|26|41|0.956%|
| Union score |30|22|33|28|44|1.012%|

**Lead candidate for independent replication: retain Experiment 79 alarms and add the context model.** It tied the mix extension in detections with one fewer false alarm. Relative to Experiment 79, five more repaired trucks were detected, including five more at least six steps early. Four additional detections occurred on each schedule, with overlap. False alarms rose by six. Sensitivity was 31/664 (4.67%) versus 26/664 (3.92%). The observed negative-truck rate was 40/6,401 (0.625%). This is still just 31 warnings among 664 repairs. The 633 missed repairs preclude a deployment claim.

The 13-rule limit uses the exact one-sided binomial upper endpoint with error 0.05/13 for the eight original and five additional union rules. This is a sensitivity analysis for a finite comparison family, inspired by [risk control through testing](https://arxiv.org/abs/2110.01052). It does not cover selection of the new family after reviewing outcomes or earlier experimentation on this fleet. The original calibration guarantee cannot be transferred to an OR of separately calibrated alarms. The 1% target is supported empirically for the context extension. A confirmatory population claim needs a fresh independent evaluation with the policy frozen.

Adding context preserves all baseline alarms by construction. The exact two-sided discordant-pair value is 0.0625 (Holm adjustment across the five extensions gives 0.125). This nested comparison does not test superiority at equal false-alarm cost. The combined extension gained eight and has a nominal adjusted value of 0.0391 within the extension family, but its adjusted risk limit exceeds 1%. Neither supports a claim of statistically proven superiority within the risk constraint.

The strongest publication finding is the contrast between joint score calibration and retaining separately thresholded alerts. The same secondary model can lose existing warnings under a new threshold or preserve them while spending additional false-alarm capacity. Report both sides. Validate the context extension against a baseline recalibrated to matched risk on unseen trucks before asserting novelty or superiority.
