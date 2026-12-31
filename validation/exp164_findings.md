# Experiment 164 | Frozen calibration and a separate agreement rule

The frozen 20-partition procedure replicated 466 first warnings on the original 284 evaluation engines. A separate exploratory extension reached 467 with no observed false alarms. No fresh labeled cohort qualified. See the [protocol](exp164_protocol.md).

## Cohort eligibility

After removing engine identifiers, exact comparisons of cycles, settings and sensor histories matched all 4,947 candidate records from local copies and archives to known histories. These counts include duplicates. The 709 standard training engines informed the follow-up models and all 707 standard test engines were already studied. The [PHM Society repository](https://data.phmsociety.org/nasa/) explains that challenge test RUL labels are withheld. The labeled PHM08 training histories in the project were used in fitting pooled models. [Prior DS02 transfer](exp154_findings.md) involved different sensor definitions and adapted models. Reusing it cannot validate this frozen procedure. A compatible unused cohort with known cycle-level remaining life is still required.

## Original split

| Rule | First warnings of 1,427 | True urgent decisions | False alarms |
|---|---:|---:|---:|
| Maximum margin |467|36,627|26|
| Recent levels |464|36,587|0|
| Trend extension |466|36,637|0|
| Frozen combination |466|36,637|0|
| Combination plus agreement |467|36,672|0|

Every follow-up method used 6,120 simulated readings. Maximum margin required no extra readings. The frozen procedure retains the 20 sets of inner calibration folds from Experiment 163. Thresholds are recomputed on calibration engines for each new split. The original split reproduced all three 20-partition controls exactly.

The additional branch accepts a remaining request only if the lesser of the trend and recent-level scores exceeds the largest such minimum on nonurgent calibration disagreements. Only three calibration engines contributed these examples. The original cutoff was 0.39894. At FD002 unit 103, cycle 175, the weaker score was 0.45217. The extra branch recovered this first warning and added 35 true urgent decisions overall. It preserves prior calls by construction. Only FD001 unit 20 remains missed relative to maximum, offset by a protected FD004 unit 238 warning. Equal totals do not mean identical coverage. Overall 960 original first warnings were still suppressed.

## Stability and originality

Across ten overlapping five-fold repetitions of the 707 engines, agreement added no false alarms relative to frozen. It gained one and two first warnings in two repetitions and tied eight times. It added 0 to 39 true urgent decisions per repetition. Both methods passed 1,197 of 1,200 checks against the 1% limit. Zero additional alarms is different from zero total alarms. The frozen combination gained first warnings over trend alone in only one repetition and added six false alarms in another.

The [earlier case analysis](exp162_audit.md) informed this design. The paired CSV subtracts each comparator from frozen. The interval for the extra first warning with agreement includes zero. The minimum-score rule alone cannot support a priority claim. The candidate paper contribution is quantifying which genuine warnings an extra inspection protects at fixed measurement cost, including whether moderate agreement adds value beyond strong trend evidence. A credible test would compare agreement with trend alone on unseen engines and report unique visits, delays and absolute alarms.

## Reproduction

    python experiments/exp164_screen.py
    python experiments/exp164.py ../exp151_cache
    python experiments/exp164_check.py

The screen uses local archive locations and may find different counts elsewhere. The run used --cached with the unchanged Experiment 162 follow-up scores saved by Experiment 163 preparation. Default execution rebuilds them. The checker compares baseline cells with Experiment 163, verifies the frozen results against its sensitivity analysis, and checks alarm limits, costs and preservation.
