# 171 | Can longer histories distinguish imminent failure?

Do not adopt this confirmation rule. On the previously studied DS08 split, 18 of 772 nonurgent flights triggered alarms (2.33%, maximum seven allowed). Only 11 of 25 original first urgent warnings survived on time. Thirteen were delayed by 1–9 flights and engine 77 received no urgent warning. Engine 74 kept its first warning at flight 65 and all 31 urgent calls.

| Method | False alarms | Engine 74 false alarms | On time | Urgent calls / 775 |
|---|---:|---:|---:|---:|
| Original | 27 | 17 | 25 | 582 |
| Current scores | 22 | 16 | 17 | 566 |
| Longer history | 18 | 13 | 11 | 551 |

The current scores already encode some history. Adding 6, 12 and 24 flight trajectories removed four more false alarms at the aggregate cost of six fewer on-time first warnings and 15 fewer urgent calls. All remaining false alarms occurred 31–45 flights before failure, on engines 74 (13), 68 (3) and 69 (2). The forecast filtered distant alarms but struggled near the 30-flight boundary. Remaining life defines urgency here, not the physical onset of degradation.

## Why calibration was optimistic

The original rule uses the maximum negative score on these same calibration engines. By construction there were zero original false alerts in 989 nonurgent calibration flights. Consequently the second stage never saw a premature calibration alert. Its threshold was determined entirely by the weakest of 20 genuine first calls. Both variants retained all 20 and the two calibration policies coincided. This cannot independently validate 1% control.

Even retrospectively, for either forecast a single threshold keeping all 25 first calls would keep all 27 false alarms. Allowing seven would retain at most one original first call. This bound applies only to these fitted forecast rankings. The history model also uses extra measurements and has no demonstrated superiority.

For a future study, generate out-of-engine alerts by withholding each calibration engine from the original cutoff calculation. Check for adequate premature alerts before fitting a second stage. Keep an independent fleet for final assessment. No test labels should select the threshold.

## Reproduction

Run python experiments/exp171.py PATH_TO_VERIFIED_DS08 from the repository. See exp171_protocol.md for the fixed design. Checks cover within-engine time order, history prefix consistency through flight 40, reference counts, and reconciliation of urgent calls and delays. The bounds file uses test outcomes only for the retrospective feasibility calculation.
