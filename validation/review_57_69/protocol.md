# Proposed independent validation study

**Status: design only.** No new site, data access, ethics clearance, registration or enrollment is claimed. The following design choices are proposals. Freeze the completed site annexes, code revision, inputs and analysis plan in a time-stamped registration before anyone examines confirmation outcomes. The Git commit documents the proposal. It is not a registration.

## Question and candidate

Can the binary selector increase net fault detections per 1,000 additional readings at two new sites without sacrificing hidden or visible recall or exceeding one false alarm per 100 healthy inspections? The test concerns the selector under a common decision rule. It does not claim that the calibration rule itself is novel or superior.

Use the binary router and residual calibration at revision 3909e4a61cf9f43adf8d99b47fe6d77efdce58a8, specifically [training](../../experiments/exp69_acquire.py), [training targets](../../experiments/exp66_gain.py) and [final decision logic](../../experiments/exp69_score.py). The last file defines the final alarms. The split-alarm flags in base files are diagnostics only. For each initially negative case all policies acquire exactly one further group. Preserve every first alarm and skip its follow-up. Never carry second readings into later histories. This choice generates the same first decisions for every comparator.

**Independent implementation check.** Before locking, replay at least one published AI4I seed and check initial, branch, cost and final decisions. Replace the AI4I-specific loader, physical features and group definitions with a documented site adapter. Drop engineered features without an equivalent sensor. Define all such changes in the annex before the pilot. Apply identical transformations to all policies. Only clock-corrected earlier first readings from that machine may supply history.

## Sites and access

Recruit two independent operators with distinct machine families. Proposed examples are instrumented pumps and electric drive trains with separate maintenance records. Neither may supply machines or transformed copies used in Experiments 1–69. Prefer different operators, locations and maintenance teams. Require three operationally feasible overlapping sensor groups with one to three additional distinct readings per possible follow-up. Predefine the units, refresh rate, tolerable timestamp skew and valid orderings. If these cannot be supplied, declare this protocol infeasible for that site before enrollment. Do not invent visibility labels.

- Obtain written data-use and site approvals. Run in shadow mode, with normal inspections, alarms and maintenance unaffected. Keep the joined data, identifiers and local decisions private. Publish only approved aggregates.
- A site custodian checks serial numbers, machine lineage, duplicate windows and dates against development data and across partitions. If assets share a controller or process that couples errors, cluster at that level and use its pseudonymous ID as the machine key. The protocol estimates effects conditional on the two sites. It cannot generalize statistically to all sites.
- At each site designate disjoint fitting, calibration, planning-pilot and final-test clusters. Fit separate site models, then evaluate later, consecutively eligible machines prospectively for a fixed monitoring horizon. Use fitting data only for normalization, history selection and any inner grouped cross-fitting. No pilot measurements in fitting or in the final test. No changes to the model after pilot results without a new pilot and a new lock.
- Require complete parallel reference measurements for every candidate action so each policy can be replayed without differential verification. This estimates counterfactual acquisition cost. It does not demonstrate actual savings until an operational trial measures them. Include all routine healthy visits, not just sampled controls.

## Outcomes and timing

Before enrollment, define the decision clock, prediction horizon, acceptable reference delay, episode recovery window, blackout after repair and precise inclusion criteria for each site. Use a fixed scheduled inspection grid independent of model scores. Predefine one index inspection per confirmed fault episode, the last eligible visit at or before adjudicated onset within the locked horizon. Never use onset for selecting the action or constructing its features. Exclude repeat fault visits from primary episode counts. Report counts of all exclusions. Include healthy opportunities from the same grid outside episode and blackout windows. This endpoint differs from counting every benchmark row.

An independent panel blinded to model scores confirms fault status and onset from maintenance, teardown or independent instrumentation. A second reviewer resolves disagreement under a written rule. Pre-map each fault mechanism to sufficient sensor sets by engineering knowledge, before test labels are joined. A fault is visible when the initial group contains a complete sufficient set, hidden when none is contained, or unknown when this cannot be adjudicated. Unknown-visibility faults count in overall yield but neither subgroup. Unresolved fault status must never be coded as healthy. Report missingness by site and method. Require a complete-case paired set and report the excluded fraction. If reference status or counterfactual measurements are missing for more than 5% of eligible opportunities, or visibility is unknown for more than 10% of confirmed episodes, withhold confirmation and report sensitivity bounds assigning unknowns both ways.

Both schedules use the same records. Draw one uniformly random first group per visit and one cyclic sequence with a random starting phase per machine. Freeze group order and generator PCG64, seed 70001 for random and 70002 for rotation, sorted by site, machine and timestamp. Reset state at machine boundaries. Archive assignments before joining outcomes. Simulated schedules are paired sensitivity to acquisition, not two independent datasets.

## Comparators and calibration

All arms receive identical fitting labels (binary only), data access, calibration clusters, first detector, two-group detector, eligibility, time budget and follow-up opportunities. Diagnostic modes are for evaluation only. Freeze hyperparameters and seeds in the site annex. Compare candidate to all six arms.

| Code | Action when first inspection is negative |
|---|---|
| candidate | Predict which follow-up gives the higher out-of-fold score on positive fitting examples, with a separate healthy class. |
| log_gain | Maximize predicted log-loss improvement from the shared cross-fitted scores. |
| per_sensor | Divide the same estimated improvement by the number of new readings. |
| brier | Maximize estimated reduction in squared probability error. |
| coverage | Buy the group adding the most sensors. Break ties by group order. |
| prior | Select the group with the largest absolute standardized earlier deviation among new sensors. Use [the fitting-only history rule](../../experiments/exp67_policy.py). |
| no_history | Refit the candidate router without past inputs. Leave the final detector unchanged. |

For each site and schedule use the higher 99.3rd percentile of healthy first scores for the first alarm, with strict exceedance. For each policy set q = floor(0.008 N) minus first alerts among N healthy calibration visits. Among first negatives, use the (q+1)th largest second score with strict exceedance. If q is negative or the rank is undefined, declare infeasible and do not tune the rule. No labels from final machines in any threshold. This constrains observed calibration counts only. Audit first-alert retention for every arm and row, not just in aggregate.

## Primary decision and analysis

For each site and schedule, pool counts over enrolled independent clusters. Yield = 1,000 × newly detected confirmed episodes / all extra readings, including those on healthy visits. Charge unique additional sensors once. Recall = (initial + added true detections) / confirmed episodes in the relevant stratum. False alarms per 100 = 100 × (initial + added false alarms) / healthy visits. No follow-up is charged after a first alert. Log actual latency, time, energy, staffing and whether a separate visit was needed. Report yield per cost unit using frozen site prices as secondary. Fewer readings do not imply lower real cost.

For each of four site/schedule cells require all 19 conditions:

1. Six one-sided lower bounds for candidate minus comparator yield must exceed zero.
2. Six lower bounds each for the paired hidden and visible recall differences must exceed −1 percentage point. The proposed margin follows the earlier development target and needs engineering justification before registration.
3. The one-sided upper bound for candidate false alarms must be below one per 100. Equivalently the lower bound on headroom must exceed zero.

Require zero revoked first alarms for all arms, including after missing-data handling. Use all 76 simultaneous one-sided Bonferroni limits at family error 0.05. For a ratio r = sum X / sum Y, use cluster influence (X − rY) / mean(Y), scaled to metric units. Subtract paired influences before computing sample SD and divide by square root of independent clusters. [study.py](study.py) implements these asymptotic checks. Schedules reuse machines. Bonferroni does not require independent contrasts. Report absolute metrics, paired estimates and limits. Record uncertainty or a missed criterion without calling it equivalence. No weighted average can rescue a failed site or comparator.

Use influence limits only for adequately supported counts. Require at least 100 independent test clusters per site and at least 30 contributing clusters per site and schedule for hidden positives, visible positives, candidate false alarms and each paired discordance driving a comparison. Check these from the private event log. Zero variance, unsupported rare outcomes, dominant clusters or undefined denominators mean inconclusive. As a diagnostic, rerun leave-one-cluster-out and paired cluster bootstrap with 10,000 draws, seed 70003, preserving both schedules per cluster. If conclusions depend on one cluster or the estimators disagree, report instability and withhold the broad claim. The scoring script checks aggregate arithmetic and primary intervals only. Event integrity, support checks and sensitivity analyses require the private audit.

## Enrollment and lock procedure

Use a separate planning cohort to estimate paired cluster SDs, never assume the 120 reused AI4I systems represent either site. Choose before the pilot a design alternative of +0.5 net detections per 1,000 readings versus each comparator, equal subgroup recall (one point above the margin), and 0.7 false alarms per 100 (0.3 below limit). Verify that sites consider these material. These are planning assumptions, not observed effects.

Run python study.py plan pilot.csv. For each criterion compute ceil(((3.2125 + 3.0078) × pilot SD / design gap)²). The quantiles allocate one-sided 5% family error and 10% family miss probability across 76 tests. This is a conservative large-sample approximation targeting at least 90% joint power under the design alternatives, not a power guarantee. Use the maximum over both schedules and all criteria within site, the support requirements and the 100-cluster floor. Inflate for 10% attrition by dividing by 0.9 and rounding up. Example only: SD 2 for paired yield, 3 points for paired recall and 1 for false alarms suggest 620, 349 and 430 evaluable clusters respectively. The maximum requires 689 enrolled per site before additional rare-event adjustments. These figures are illustrative. Do not enroll from them.

Before unblinding, simulate the planned size with whole pilot clusters and the actual ratios and prevalence. Review feasibility and lock the fixed test size and end date. If the pilot cannot estimate the required variances or enrollment is infeasible, report a feasibility study only. No efficacy peeking, outcome-driven sample extension, post-hoc exclusions, threshold rescue or comparator removal.

## Data handoff

Keep one protected event ledger containing site, cluster, machine, visit, timestamp, episode, reference source, onset, mode, visibility, schedule, first sensor set, past-only feature audit, branch scores, cutoffs, follow-up actions, per-action costs and time. Hash model files, code, cohort manifests and predictions before the independent adjudicator joins outcomes.

Export one row per site × independent machine cluster × schedule × method using [machine_template.csv](machine_template.csv). Counts healthy, hidden, visible and unknown partition the verified opportunities. Suffixes fp, h, v and u denote healthy false alarms and detections in the three fault groups. first counts reflect the common initial decision. added counts include only originally negative cases. readings sums newly acquired sensors. lost_first counts revoked alarms. Use globally unique pseudonyms, all seven arms and both schedules. Run python study.py score confirmation.csv in the private study workspace. Do not commit either input. A failed integrity check blocks analysis.

**Open dependencies:** independent partner sites, documented group semantics and visibility mappings, event rates, site approvals, the planning cohort, final enrollment targets and a locked registration. No email or recruitment is part of this design.
