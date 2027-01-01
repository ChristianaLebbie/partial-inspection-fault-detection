# 174 | Advisory versus urgent decisions

No tested rule met the joint target of at most seven false urgent calls in 772 nonurgent flights and urgent status at all 25 original first warnings. Do not use advisory retention as evidence of urgent protection.

| Policy | False urgent | Urgent hits / 775 | First urgent retained | Advisory only at first | Engines ever urgent within window |
|---|---:|---:|---:|---:|---:|
| Original | 27 (3.50%) | 582 | 25 | 0 | 25 |
| 173 current | 48 (6.22%) | 634 | 25 | 0 | 25 |
| Boundary strict, primary | 25 (3.24%) | 584 | 17 | 8 | 24 |
| Base strict | 22 (2.85%) | 563 | 15 | 10 | 25 |
| Boundary budget | 48 (6.22%) | 634 | 25 | 0 | 25 |

## Consequences of the primary rule

Of the 25 original first urgent calls, three engines also received an earlier genuine urgent call and 14 first triggered at the original time. Seven escalated later (66, 70, 73, 79, 81, 86, 87, delays 1–4 flights). Unit 77 never escalated within the urgent window. Against the original, 18 additional urgent flights were flagged and 16 were lost, a net gain of two. This does not establish superiority.

The advisory channel did not remove any notifications versus 173. It reclassified 73 calls, including 50 on genuinely urgent flights, 15 with 31–45 flights remaining and eight with more than 45 remaining. The combined nonurgent notification rate remained 48/772. Of 25 false urgent alarms, 24 occurred with 31–45 flights remaining. Engine 74 contributed 16. Even removing those 16 leaves nine. The time windows describe proximity to failure and cannot identify a sensor fault by themselves.

## Calibration and limits

Five premature candidates among 502 nonurgent calibration flights already fit the budget. This left the budget rule inactive (negative infinity cutoff). Both strict rules rejected all five, but the cutoff did not transfer. Retrospectively, keeping all 25 first calls urgent requires at least 44 false urgent calls with the boundary score or 27 with the base score. Either ranking permits at most one exact first under seven false alarms. The test labels used for these bounds never set thresholds. These conclusions apply to these scores and this previously studied cohort only.

Run python experiments/exp174.py PATH_TO_VERIFIED_DS08 with the archive described in exp165_findings.md. See exp174_protocol.md for the design. Checks reproduce 173, reconcile the three status categories, verify timing and cross-check paired changes against the original. Results are exploratory and do not justify deployment.
