# Experiment 98 — Does the FD004 gain survive a change in engine mix?

## Decision

The proposed method improved fleet average precision (AP) in both available FD004 cohorts. The improvement survived every single-engine omission. Neither cohort passed the primary test for superiority across different engine mixes. A separate, prespecified test supported better ranking of readings within the 53 test engines that reached the fault window. That result cannot establish performance on the other 195 test engines or on a new fleet.

## Primary test — rank all readings across engines

| FD004 cohort | Comparator | AP gain | Adjusted interval | Positive after omitting one engine |
|---|---|---:|---:|---:|
| 249 complete histories | Ordinary stacking | +.001253 | [−.000339, .002482] | 249/249 |
| 249 complete histories | Generic correction | +.000362 | [−.000213, .000834] | 249/249 |
| 248 truncated histories | Ordinary stacking | +.002421 | [−.005721, .010848] | 248/248 |
| 248 truncated histories | Generic correction | +.000825 | [−.002076, .003750] | 248/248 |

Each omission removes one engine from evaluation, without retraining. The smallest remaining gains over stacking were .001124 and .001603. This rules out dependence on any single evaluated engine for the sign of the observed gain. When resampling many engines together, the intervals allow both gains and losses. Repeating schedules does not increase the number of independent engines.

## Secondary test — rank each engine's own readings

For each engine with readings both inside and outside the final 30-cycle window, calculate AP within that engine, then average with equal engine weights. The boundary at 30 remaining cycles is included. This estimates whether high scores concentrate near failure within an engine. It cannot measure whether an engine at risk outranks a healthy engine elsewhere in the fleet.

| Eligible engines | Comparator | AP gain | Adjusted interval |
|---|---|---:|---:|
| 249 complete | Ordinary stacking | +.000462 | [−.001232, .001739] |
| 249 complete | Generic correction | +.000053 | [−.000445, .000493] |
| 53 truncated | Ordinary stacking | +.005772 | [.001727, .011145] |
| 53 truncated | Generic correction | −.000248 | [−.004129, .002865] |

The supported gain on 53 engines is about 0.58 AP percentage points. There was no clear advantage over the generic correction on this endpoint. Selection by observed failure window makes this a retrospective diagnostic. It provides no estimate of false alarms among the excluded engines.

## Interpretation for Chapter 6

The bounded correction improved average precision over ordinary stacking in both FD004 cohorts. On the truncated test trajectories that reached the fault window, it also improved within-engine ranking. The fleet-level differences were sensitive to the composition of the evaluated population. Consequently, the evidence supports a within-engine benefit for this subgroup and a positive observed fleet difference, with uncertainty about generalization to other fleet compositions.

## Design and checks

The [protocol](exp98_protocol.md) fixed the endpoints before this analysis. The complete cohort uses grouped out-of-fold predictions from [Experiment 94](exp94.md) for three seeds. The separate test set uses the 20 random schedules from [Experiment 97](exp97.md). The fits share training information. Both cohorts have been examined before. This is a robustness audit, with no new population and no pooling across cohorts.

For each cohort we averaged paired AP differences over schedules within each of 10,000 whole-engine bootstrap draws. The same engine counts were used for both methods and every schedule. Two-sided 98.75% percentile intervals adjust for four comparisons in each of the primary and secondary families separately. They condition on the fitted predictions. All 69 historical AP scores were reproduced within 1e-10. A separate check recomputed eligibility from raw cycle counts and remaining-life files and compared all four fleet gains with previous exports.

Additional resampling cannot resolve the missing independent population evidence. A stronger test requires independently generated FD004-condition trajectories with documented simulator settings, fault modes and follow-up, or new equivalent measured trajectories. Changing the primary outcome after reviewing the results would answer a different question.

Run python experiments/exp98.py and python experiments/exp98_check.py with local data and caches from Experiments 94 and 97.

[Results](../results/exp98_tests.csv) · [Analysis](../experiments/exp98.py) · [Checks](../experiments/exp98_check.py)
