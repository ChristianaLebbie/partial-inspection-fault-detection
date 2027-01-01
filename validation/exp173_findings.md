# 173 | Continuous risk under partial inspection

Neither rule meets both targets on the previously examined DS08 cohort. Keep the reference for comparison. Do not replace it on this evidence.

| Rule | False / 772 | Urgent / 775 | Original first flights retained | Earlier / same / missed engines |
|---|---:|---:|---:|---:|
| Reference | 27 (3.50%) | 582 (75.10%) | 25 | 0 / 25 / 0 |
| Current scores | 48 (6.22%) | 634 (81.81%) | 25 | 16 / 9 / 0 |
| Added history (primary) | 43 (5.57%) | 627 (80.90%) | 24 | 15 / 9 / 1 |

An earlier hit counts only within the final 30 remaining flights (including zero). Exact retention also checks the original flight itself. Current scores already contain scheduled history. Adding longer trends missed unit 77 entirely. Neither rule removed any of the original 27 false calls. The current model added 52 correct and 21 premature calls. The history model added 49 correct and 16 premature calls while removing four correct calls. Unit 74 contributed 24 and 19 premature calls respectively, versus 17 originally. Even eliminating its false calls entirely would leave 24 for either rule.

## What changed

All 797 second-stage training flights informed the classifiers. Both thresholds used 502 nonurgent calibration flights, giving five premature calls each (0.996%). This fixes the scarcity of calibration opportunities in 172. It did not transfer to the evaluation fleet. Calibration and test percentages describe flights clustered within engines, not a future guarantee.

The retrospective threshold diagnostic ranks all 772 nonurgent scores. A first score must strictly exceed the eighth highest negative to survive a seven-alarm budget. Only one of 25 does for either rule. Keeping every first would force at least 27 premature calls for current scores and 61 with added history. Thus no common threshold on either fitted score meets both goals. These bounds use test labels only for diagnosis. They do not rule out other models.

Run python experiments/exp173.py PATH_TO_VERIFIED_DS08 with the verified archive described in exp165_findings.md. See exp173_protocol.md for the split and fixed design. The script verifies causal history prefixes, baseline totals, exact timing and paired gains and losses. This is exploratory, not validation on untouched equipment.
