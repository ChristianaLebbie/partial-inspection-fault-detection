# Experiment 72 | Protect the complete minimum-cost alarm

## Question

Can an inspector omit a measurement while retaining every alarm that the routine cheapest follow-up would have produced? Experiment 71 sometimes lost visible faults relative to that comparator, despite preserving first alarms. Here the reference includes **both** stages. The reference in each comparison uses exactly the same features, fitted models and thresholds as the protected policy. Protection relative to an unrelated detector is not implied.

## Decision rule and proof

Keep all first alarms. Otherwise consider the score that would result from buying the cheapest remaining sensor group. In each boosted tree follow the known branch for unchanged, observed features. For every unknown feature take the larger child bound, recursively. This includes all possible completions, even if different trees choose incompatible values. Add the intercept and tree bounds and apply the increasing logistic function to obtain U. Only initial information enters this calculation.

For any completion, the actual leaf value cannot exceed the maximum over reachable leaves. Summation and the logistic function preserve this inequality. If U is at most the strict second-stage cutoff, no completion can trigger that alarm. Skip the follow-up. Otherwise buy the same group and apply the same test. Therefore, in exact arithmetic under stable features and a valid bound:

* Every reference decision is identical on every record. This includes false alarms. For any subset, including visible and hidden faults on any machine, the number detected is unchanged. This protects whatever the reference detects. It says nothing about missed faults or absolute sensitivity.
* New readings never exceed the reference count. The reduction is strict whenever a positive-cost visit is skipped. This assumes no acquisition cost for computation and ignores processing time.
* Strict universal superiority is impossible. A reference with perfect detection, zero false alarms and zero extra measurements cannot be improved on any of those three axes. Even with a paid follow-up, if the decision depends on an unknown binary reading that can take either value, an exact replica must measure it. The defensible result is conditional cost savings with equal decisions.

The implementation uses a 0.001 margin cushion for floating-point arithmetic. This is not a formal rounding proof. Every replay checks the calculated upper bound against both measured completions and asserts decision identity before any extension. Production use requires a verified numerical bound, stable preprocessing, immutable observed features and fallback to measurement whenever a bound is uncertain. Never use the unobserved completion as a runtime check.

## Experiments and controls

See [Experiment 71](exp71.md) for partitions, masks, targets and controls. Keep its AI4I tests and three hydraulic targets with both schedules. Compare hydraulic cycle means against the same physical channels summarized by mean, minimum, maximum, standard deviation and 60 one-second means and standard deviations. This costs the same number of channels under the simulated metric, but requires access to sampled signals. It need not have equal transmission or storage costs. No change to the test cycles. The enriched comparison is post hoc.

**bounded** is the primary exact-replay method. **rescue** is a separate exploratory extension. After ruling out a cheap alarm it may instead purchase the alternative if the history policy requests it. The extra cutoff uses the remaining calibration allowance up to 1% versus 0.8% for the reference. When calibration has too few negative purchases it disables extra alarms. It can add false positives and does not inherit the cost guarantee. Compare it separately.

## What could be new?

[Chen et al., NeurIPS 2019](https://papers.nips.cc/paper_files/paper/2019/file/cd9508fdaa5c1390e9cc329001cf1459-Paper.pdf) already bound ensembles using reachable leaf scores. [Janisch et al.](https://arxiv.org/abs/1711.07364) already optimize stopping and costly observations. [Two-stage fault sensing](https://doi.org/10.3390/s26165065) also predates this study. The narrower contribution to evaluate is using an upper bound before inspection to retain the full cheap alarm, separating guaranteed savings from optional historical recovery, and auditing actual visible losses against the complete comparator. The bound and the idea of stopping are prior art. This targeted comparison cannot establish priority. Direct comparisons to other exact acquisition schemes on independent machines would be required for a stronger publication claim.

## Reproduction

Run python experiments/exp72.py with the [original hydraulic ZIP](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip) as its argument in the Experiment 71 environment with XGBoost 3.2.0. Then run python experiments/exp72_check.py. The checker compares the unchanged arms with Experiment 71, tests protection and writes the [summary](../results/exp72_summary.csv). [Fold records](../results/exp72_counts.csv) include the cheap threshold and maximum test cheap score for diagnostic purposes only. The certified column counts possible omissions for the shared bound, regardless of the arm's actual purchases.

## Results

The 434 fold-by-policy rows reproduce all 280 matched Experiment 71 rows on their original inputs. The bounded rule retained every individual cheap decision, including all mapped visible detections. AI4I readings were unchanged in all ten schedule-seed comparisons. The numerical upper bound was too loose to skip any visits there. The rescue extension produced no additional detections in the primary tests. The savings below apply only to the matched hydraulic waveform comparator.

| Target | Schedule | Mean-only TP | Waveform TP / positives | Waveform FP / negatives | Cheap readings | Bounded readings |
|---|---|---:|---:|---:|---:|---:|
|Pump|Random|241|246/246|0/195|369|369|
|Pump|Rotation|240|246/246|0/195|356|356|
|Valve|Random|0|221/293|1/148|284|180|
|Valve|Rotation|0|170/293|1/148|405|246|
|Accumulator|Random|0|7/408|0/33|592|289|
|Accumulator|Rotation|0|8/408|0/33|586|297|

For both mean-only valve and accumulator tests, the largest cheap follow-up test score was at or below its calibration cutoff. The strict rule could never fire on those test scores. The waveform improvement belongs to the representation shared by both policies. Skipping saves readings without adding detections. The 49–51% accumulator savings coincide with very poor recall and should not be used to justify deployment. The tests cover one hydraulic rig, with no adjudicated fault visibility. Exact agreement entails no subgroup losses relative to the comparator even when the subgroup labels are unknown. It cannot measure absolute visible recall in that situation.

A further [published feature acquisition disclosure](https://patents.google.com/patent/US20260037872A1/en) discusses preserving full-model predictions with fewer inputs. This weakens a broad originality claim. A defensible paper would focus on the comparative evidence for conditional savings, the failure of mean-only sensing and the difference between agreement and useful fault detection. These observations alone do not establish methodological priority.

## Supplemental pressure test

Repeat with --pressure after the ZIP path to generate [42 supplemental rows](../results/exp72_pressure.csv). Add PS2 to groups 0 and 2, PS3 to group 1. This changes both information and cost. Under random and rotating inspections respectively, valve detections reached 293/293 but false alarms rose to 31/148 and 28/148. Pump detections stayed at 246/246 with 6/195 and 7/195 false alarms. Accumulator detection remained 8/408 both times. Reject this configuration for the one-per-100 target. The bounded policy again reproduced all cheap alerts.

No fleet-level validation is implied. The shared rig and repeated test windows cannot substitute for separate operators and independently adjudicated outcomes in the [validation protocol](review_57_69/protocol.md).
