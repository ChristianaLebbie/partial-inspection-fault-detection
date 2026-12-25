# Experiment 71 | When does history justify another inspection?

## From finding to design

Past readings can help when the present inspection misses an informative channel. Mixing those readings directly into an alarm can suppress a valid current alert. Experiment 70 also showed that buying more channels can waste readings. Here the first classifier uses current information alone. Its alerts are irrevocable. History can influence only two decisions after a negative inspection, whether to acquire again and which of two groups to acquire. The final classifier reads the combined present channels. This keeps stale values out of both diagnostic scores.

For each planning record, replay both actions. A newly triggered true alarm earns 1, a false one costs 1 and each new channel costs 0.01. These are research weights, not economic estimates. Use the maximum negative planning score for the first threshold and the higher 99.5th percentile of negative scores for each second action. Fit a two-output random forest to estimate these rewards on first negatives. Stop if neither expected reward is positive. Otherwise take the better action, resolving ties in favor of minimum cost. The model learns from threshold crossings, unlike the earlier positive-case score target.

On separate calibration data take the maximum negative current score as the strict first cutoff. For each policy allow floor(0.008 × number of negatives) additional false alerts. Use strict exceedance of the next largest purchased negative score. If fewer than or equal to the allowance are purchased, all purchases trigger. This last case can generalize poorly. Calibration cannot guarantee a population rate. Planning targets approximate the final policy because deployment cutoffs change after fitting.

## Tests and controls

- AI4I uses five system-held-out folds for each of five seeds per schedule. Each training partition separates model fitting, learning the decision rule and calibration by system. Only the decision rule sees history. Hidden and visible follow the benchmark mechanism map. Unmapped cases count in totals only.
- [Hydraulic data and sensor definitions](exp70.md) use cycles 1–882 for fitting, 883–1323 for planning, 1324–1764 for calibration and 1765–2205 for evaluation. Targets are pump leakage, valve condition below 100 and accumulator pressure below 130. Each is evaluated separately. The three labels share one rig. Sensor means discard transient information. This reused test period is exploratory. The changes in training size, features and calibration prevent attribution of differences from 70 to one factor.
- **cheapest** always buys the cheapest eligible group after a negative. **current** learns both decisions without history. **history** is the redesign. **same_gate_cheap** repeats its purchase timing but buys the cheapest group. **always_route** uses its chosen group on every first negative. Each arm recalibrates its second cutoff. Always buying outside the learned purchase region is an extrapolation.
- For an initial alarm A and second alarm B the final flag is A OR (purchase AND B). Thus every first true positive is retained in any subgroup, including visible faults. This guarantee refers only to the same first detector. It does not imply parity with another two-stage procedure or protection of visible faults missed initially.

## Novelty and reproducibility

[Janisch et al.](https://arxiv.org/abs/1711.07364) already study acquisition versus stopping with costs. [Loss-based acquisition](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) also predates this analysis. The narrower contribution under investigation is separating historical routing from present-only diagnosis and testing incremental alarm yield against a timing-matched cheap control. No priority or publication claim follows from these experiments. A direct comparison against implemented prior methods and new machine-level tests with independent visibility labels remain necessary.

With Python 3.11, the project environment, AI4I and the original [UCI archive](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip), run `python experiments/exp71.py PATH_TO_ZIP` then `python experiments/exp71_check.py`. See [fold counts](../results/exp71_counts.csv), [mean counts and pooled rates](../results/exp71_summary.csv) and [per-seed history minus control differences](../results/exp71_differences.csv). Blank rates have zero denominator or unavailable labels. Repeated seeds share cases. These are descriptive comparisons, not independent significance tests.

## Results and scope

AI4I means over five seeds, each covering 348 faults and 9,652 negatives. The following table compares the redesign with always buying the cheapest follow-up.

| Schedule and method | Detections | Hidden detected | Visible detected | Extra readings | False alarms per 100 negatives |
|---|---:|---:|---:|---:|---:|
| Random, history | 222.2 | 133.8 | 87.6 | 3,484.0 | 0.850 |
| Random, cheapest | 186.6 | 96.8 | 89.4 | 9,935.6 | 0.974 |
| Rotating, history | 217.4 | 127.2 | 89.6 | 3,010.4 | 0.874 |
| Rotating, cheapest | 191.0 | 99.2 | 91.4 | 9,946.2 | 0.897 |

All ten paired settings improved overall and hidden detections and reduced readings. Visible recall declined in six, with a worst change of −6.42 percentage points. This fails the proposed one-point protection margin. Mean alarm rates are descriptive, not upper confidence bounds.

Against the same learned structure without history, history added 18.0 and 16.8 detections on average, including 1.8 and 3.0 visible detections. It required 82.2 more readings under random inspection and 356.4 fewer under rotation. With purchase timing held fixed, the learned group choice added 52.4 and 45.4 detections over cheapest but consumed 1,673.6 and 1,378.4 more readings. Always following the learned route detected 22.2 and 27.2 more faults than the redesign at much greater cost. The preferred policy depends on the inspection budget.

For pump leakage both redesign and cheapest detected 241/246 random and 240/246 rotating with zero false alarms among 195 negatives. Readings fell from 335 to 159 and 354 to 172. The timing-matched cheapest control reproduced both results exactly in aggregate. The gain here comes from skipping inspections. Neither policy detected any of 293 valve or 408 accumulator positives under either schedule. A zero false-alarm count in those conditions is uninformative. These failures block a general superiority claim. Diagnose sensor sufficiency and score saturation on separate development data before using these targets again.

**Conclusion.** Historical routing improved the detection and cost trade-off on AI4I against routine minimum-cost follow-up. It preserved every initial alarm, yet lost some visible detections relative to the complete cheap policy. The pump result supports selective timing only. Cross-equipment protection, general superiority and publication priority remain open.
