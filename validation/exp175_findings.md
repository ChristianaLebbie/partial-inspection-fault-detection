# 175 | Individual trajectories and remaining-life uncertainty

Reject the proposed escalation rule. No variant met both seven or fewer premature urgent calls per 772 nonurgent flights and urgent status at all 25 original first flights. All 25 remain candidates by construction. Being advisory alone fails the urgent endpoint.

| Scheduled inputs and forecast | False urgent | First urgent kept | Urgent hits / 775 | Engines detected |
|---|---:|---:|---:|---:|
| Current median | 25 | 24 | 586 | 25 |
| Current upper | 24 | 22 | 578 | 25 |
| Rates median | 20 | 18 | 576 | 24 |
| Rates upper | 20 | 18 | 570 | 24 |
| Rates and age median | 19 | 15 | 566 | 24 |
| Rates and age upper (primary) | 17 | 5 | 497 | 24 |

The primary rule produced 2.20% false alarms and 64.13% sensitivity. Of 25 first calls, 19 escalated late and engine 77 never escalated in the urgent window. Against the original 165 rule, 85 genuine urgent calls were removed and none added. All 17 premature alarms occurred 31–45 flights before failure, including 14 on unit 74, two on 68 and one on 69. Compared with 174 primary this saves eight false calls but loses 12 on-time first calls on aggregate. The current median control delayed only engine 70 by two flights. It is a descriptive comparison, not a selected replacement.

## Why the uncertainty check failed

The nominal central 80% interval covered only 54.43% of calibration flights and 46.15% of evaluation flights, including 10/25 original first calls. The primary median overestimated life by 5.05 flights on average at first calls and underestimated it by 9.61 across the 48 premature candidates. On unit 74 the median underestimated life by 17.85 flights across its 95 flights. Its average short pooled score slope was 0.509 per flight versus 0.339 across all evaluation flights. These are model score changes, not direct physical wear measurements.

Adding trajectories and age increased median absolute prediction error averaged over flights from 8.66 to 9.84 flights. With age and rates held fixed, escalating on the upper estimate instead of the median saved two premature calls but cost ten first calls. The upper estimate is unreliable for deferring warnings here.

Only five premature calibration candidates set the strict cutoffs. The retrospective diagnostic compares every original first forecast with the eighth smallest premature candidate forecast. Each of the six rankings can keep at most one exact first at seven false calls with a single threshold. Keeping every first would force at least 43 false calls for the primary ranking. No test outcome set a cutoff. These limits apply to the fitted scores on this previously studied cohort only.

## Reproduction

Run python experiments/exp175.py PATH_TO_VERIFIED_DS08 using the source in exp165_findings.md. See exp175_protocol.md. Checks cover trajectory prefix consistency, candidate counts, 150 engine-policy rows, paired gains and losses and alarm timing. Interpret interval coverage as an empirical fraction of correlated flights. No independent fleet claim.
