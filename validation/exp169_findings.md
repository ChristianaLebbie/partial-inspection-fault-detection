# Experiment 169 | Can the available scores protect all 25 first warnings?

**Decision.** Do not replace the original alert rule. No tested confirmation policy met both requirements. An additional retrospective check showed why further positive reweighting of these six scores cannot reach the target on this split.

## Same engines, different evidence

The [protocol](exp169_protocol.md) retains the 45 fitting, 20 calibration and 25 evaluation engines of [Experiment 165](exp165_findings.md). This is an exploratory follow-up on previously examined DS08 flights. An urgent flight has at most 30 remaining flights including zero. Test labels identify outcomes only. Each first warning is the earliest correct original call per engine. The primary model compares residuals at the highest throttle settings (top quartile within a completed flight) with whole-flight averages and uses changes relative to the first ten flights. Initial averages use only available observations up to the current flight. The 609 original alerts each receive six additional peer readings in the primary rule, or 3,654 readings. Scheduled-only and the unchanged original require none.

The original threshold used the maximum calibration negative, leaving no original calibration false calls for training a veto. We therefore fit the review cutoff to all nonurgent calibration flights, then optionally lower it enough to preserve first calibration alerts using leave-one-engine-out reference cutoffs. All 20 calibration engines had a first alert. Neither policy sees test outcomes during calibration.

| Policy | False alarms / 772 | First kept / 25 | Urgent calls / 775 | Engines detected |
|---|---:|---:|---:|---:|
| Original |27|25|582|25|
| Experiment 166 two-way reference |17|7|557|25|
| High throttle, budget |19|13|558|24|
| High throttle, protective |24|21|572|24|
| Engine relative, protective |24|22|575|25|
| Uncentered logistic review, budget |27|25|581|25|

Experiment 166 could add new calls and used 815 reviews. Experiment 169 only reviews existing calls. The primary budget rule removed eight false and 24 correct calls. It suppressed all four correct calls on engine 77. Fifteen of its 19 false alarms occurred on engine 74. The original reference retained at least as many first alerts and more true calls than the uncentered model at the same false-alarm count and lower cost.

## Why lowering or raising a threshold fails

After scoring, we compared all 27 original false alarms with all 25 first warnings on six confirmation scores. These were uncentered logistic, engine-relative logistic, scheduled history, high-throttle, mean and minimum. All are oriented so larger means stronger evidence of urgency.

Suppose a common rule accepts a first warning. If a nonurgent flight has an equal or larger value on every score, a rule that never lowers its decision when any score rises must accept that flight too. The CSV matrix marks these pairs. Count the union of forced alarms for any desired set of first warnings. This is a necessary cost even for a rule chosen after seeing the outcomes.

* Engine 77 alone forces 22 alarms. Keeping all 25 requires at least 22/772 (2.85%). Seven alarms are allowed.
* A budget of seven allows at most two exact first warnings with these inputs. Exhaustive enumeration found a minimum of seven forced alarms for two and ten for three. This counts first alerts, not eventual detection.
* Of the 22, units 68, 69, 74 and 75 contribute 3, 3, 15 and 1. Omitting 74 alone reduces the lower bound to seven. Omitting any other single unit leaves at least 19. This diagnostic holds scores fixed. No unit was excluded from the evaluation.

The bound applies only to common coordinatewise nondecreasing functions of these six scores. It excludes other inputs, different scores, contextual decisions and policies using additional timing information. It is neither a population theorem nor an implementable performance estimate. The original maximum alert and the two-way model are outside this six-score family.

## What could support a paper

[Monotonic classification](https://simidat.ujaen.es/sites/default/files/2024-05/1-s2.0-S0925231219302383-main.pdf) and [classifier fusion](https://cmp.felk.cvut.cz/~matas/papers/kittler-pami98.pdf) are established. The candidate contribution is a pre-deployment check of how many nonurgent decisions are unavoidably accepted when a specific first warning must be protected under incomplete inspection. The original thesis question still requires paired sensor retain versus replace tests. This study covers urgency confirmation without injected faults. It does not establish publication priority. A next study should test whether new condition-matched sensor evidence breaks these conflicts before selecting thresholds. Retain all engines.

## Reproduce

    python experiments/exp169.py ../exp165_verified.pkl
    python experiments/exp169_check.py

Use the verified numeric input from 165. The checker compares 325 method-engine rows against 165, verifies the 27 visits against 166, and independently enumerates all pairs and triples of warnings. Single-score bounds and joint bounds are retrospective diagnostics.
