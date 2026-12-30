# Experiment 160 | Can we recover missed first warnings safely?

The original 48-warning gap combines 49 first warnings unique to maximum-margin confirmation and one unique to ordered confirmation. The best exploratory zero-alarm setting recovered 39 of those 49 and kept the unique ordered warning. This leaves nine to match the total and ten to recover the entire disagreement set.

## Design

Use the [Experiment 159 split](exp159_protocol.md) with 423 calibration and 284 evaluation engines. Each schedule sets its own maximum negative cutoff with strict exceedance. All extensions keep every ordered call. The [planned rescue](exp160_protocol.md) also accepts maximum calls corroborated by the larger of two exponentially smoothed expert logits. History includes only current and earlier observations within engine, target and schedule. The history union removes the maximum requirement.

After seeing the history result, we explored six weights for the higher calibration-centered margin. Each extension requires both maximum confirmation and the new weighted score to exceed their respective calibration cutoffs. The grid was exploratory and reported in full. No evaluation labels set thresholds. Earlier experiments used the same engines.

| Method | First retained of 1,427 | True urgent decisions | False alarms |
|---|---:|---:|---:|
| Ordered |419|33253|0|
| Maximum |467|36627|26|
| Planned rescue |420|33595|0|
| History union |424|34296|0|
| Pooled union |445|35120|13|
| Specialist union |442|34843|13|
| 80% |430|33978|0|
| 85% |444|34628|0|
| 90% |450|35263|0|
| 95% |458|35971|0|
| 97.5% |462|36410|13|
| 99% |466|36600|26|

The planned rescue added one first warning (paired 95% interval 0 to 3) and 342 true calls (56 to 762). The paired CSV compares planned rescue against each control, conditional on cutoffs. History union recovered one maximum-only warning and four others. Counts are repeated opportunities across schedules and targets. Zero refers to 6,259,121 negative replays in this split.

The exploratory 95% rule gained 2,718 true calls but still lost 969 first warnings. In ten overlapping five-fold evaluations of all 707 engines it produced 1,387 to 3,533 false alarms per repetition. It passed 1,197 of 1,200 condition checks, with worst near-window rate 1.73%. Ordered and planned rescue passed all 1,200 but also produced false alarms. Retain ordered as reference. The 95% setting is unsuitable as a validated replacement.

## Paper implications

[Sensor fault reconstruction](https://scholars.ln.edu.hk/en/publications/detection-and-identification-of-faulty-sensors-with-maximized-sen/) and [ordered aggregation](https://ieeexplore.ieee.org/abstract/document/87068/authors) have precedents. Changing weights alone provides weak evidence of originality. The useful distinction is between recovering the same lost warning and adding a different warning. Track both directions of disagreement at identical inspection opportunities and quantify the false alarms incurred by recovery. These comparisons isolate confirmation with common candidate calls. They cannot establish novelty or the causal effect of sensor removal. A stronger test would freeze the rule and compare retain versus exclude on unseen engines with independent corroborating sensor readings.

## Reproduce

    python experiments/exp160.py ../exp151_cache
    python experiments/exp160_check.py

The checker compares both reference rules to Experiment 159 across all splits and verifies recovery accounting and condition limits.
