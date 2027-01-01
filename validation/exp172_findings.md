# 172 | Does excluding the calibration engine fix the trade-off?

No. The reference maxima now exclude the engine being scored during calibration. The resulting confirmation cutoffs and evaluation decisions are unchanged. Do not adopt this as a solution to the joint target.

| Evaluation | Premature / nonurgent | First calls retained | Engines ever detected | Urgent flights detected |
|---|---:|---:|---:|---:|
| DS08 original | 27/772 | 25/25 | 25/25 | 582/775 |
| DS08 corrected | 18/772 (2.33%) | 11/25 | 24/25 | 551/775 |
| DS06/07 original and corrected | 0/989 | 14/14 available | 14/20 | 218/620 |

On DS08, 13 first warnings were delayed and unit 77 was missed. Units 74, 68 and 69 contributed 13, 3 and 2 premature calls. The target permits seven. On the other split, engines 47, 49, 50, 51, 52 and 55 had no original urgent call. A confirmation step can only remove calls and cannot rescue them.

## Why exclusion barely helps

For either expert, only the engine holding the unique highest nonurgent score can exceed the maximum of all other engines. With two experts this design can therefore expose premature calls on at most two calibration engines, regardless of fleet size. In practice only one contributed on each split. The main split generated one candidate against a budget of nine, the other seven against ten. Neither budget tightened the first-preserving threshold. The old calibration never produced premature examples. Correcting self-inclusion therefore improved the audit but did not solve the underlying lack of diverse examples.

Before another outcome test, replace maximum-based screening with continuous scores on all flights. Use separate engines to set and check the decision boundary. Audit both missed engines and first-call delays before interpreting false alarms.

## Scope and reproducibility

Run python experiments/exp172.py PATH_TO_VERIFIED_DS08 using the verified training archive described in exp165_findings.md. The shared pipeline accepts explicit split boundaries. Each run excludes evaluation engines from preprocessing fits, model fitting and cutoff selection. Within-engine early readings provide causal reference values. No engine ID or remaining life is used as a prediction feature. The script checks excluded maxima against direct recomputation, reference totals and first-warning timing.

These are two retrospective splits, not independent replications. Engines 46–65 are calibration engines in the first and evaluation engines in the second. No never-used labelled fleet was established. The separate public tiny-N-CMAPSS data/test_df.pkl file (SHA256 0bd442ed0ce2d088621f41028c182d43a6165553cd17f0e0a500a39f388ba944) lacks RUL labels. Its final observed cycle was not assumed to be failure. No new-equipment guarantee follows.
