# Experiment 155 | Engine 14 and warning confirmation

**Decision.** The temperature-based rule eliminated the observed false alarms but lost more early warnings. Fixed 25% weighting performed at least as well in the operational comparison. Do not promote adaptive weighting as superior.

## Design

This is exploratory reuse of the [Experiment 154](exp154_findings.md) DS02 flights. We inspected residual trends by remaining-life band, including test engines, before choosing T48 and T50. Although all fitting used engines 2, 5, 10 and 16 and calibration used 18 and 20, results on 11, 14 and 15 are no longer independent confirmation. Test engine IDs and remaining life are never prediction features.

Keep the original inspection masks, candidates and simulated errors. For each available companion reading, use a running reference from that engine's first ten flights, frozen thereafter. A missing reference defaults to the standardized fitting mean. Subtract the reference from the causal five-observation exponential mean and also include its difference from the sixteen-observation mean. Train pooled and operating-regime logistic models on the two turbine outlet temperature channels. Weight the specialist 50% in stable operation and 25% otherwise. The 25% comparator uses exactly the same features and training models.

Both additions and original warnings must clear the same confirmation threshold. For each model choose the strictest threshold needed across all calibration conditions to meet 1% for 31–45 and above 45 cycles. Ties at the cutoff are rejected. No subsequent test tuning of those thresholds. A separate exploratory follow-up uses the maximum negative candidate score within each operating regime on calibration engines only. A pass requires the overall rate and both windows to be at most 1%. Thirty conditions are 15 schedules times intact or corrupted. They repeat three engines.

## Operational results

| Rule | False alarms | True urgent calls | First warnings lost / 90 | Conditions passed / 30 |
|---|---:|---:|---:|---:|
| Experiment 154 adaptive |966|16573|72|11|
| Same scores, shared threshold |869|16523|72|12|
| All companions with engine reference |885|16516|66|16|
| Temperature adaptive |0|15689|80|30|
| Temperature fixed 25% |0|15703|80|30|
| Temperature pooled only |0|15820|80|30|
| Unweighted temperature level |0|15315|82|30|
| Follow-up adaptive by regime |0|15829|80|30|
| Follow-up fixed 25% by regime |0|15843|80|30|

With 17,490 negative and 19,530 positive replay decisions, adaptive confirmation cleared 2,997 false alarms relative to retention and suppressed 2,340 genuine calls. It added zero true and zero false warnings. It therefore gave the same decisions as confirmation alone. Relative to Experiment 154, the method lost 884 true calls while eliminating 966 false alarms. The regime follow-up recovered 140 net true calls, including one switching addition. The pooled regime follow-up tied fixed 25% on aggregate true calls and false alarms.

| Engine | False alarms 154 to 155 | First losses 154 to 155 | True calls 155 / 6510 |
|---|---:|---:|---:|
|11|11 to 0|28 to 30|5054|
|14|897 to 0|20 to 22|5210|
|15|58 to 0|24 to 28|5425|

Each first opportunity is the first correct retention warning on an intact replay per sensor, schedule and engine. A downgraded warning counts as lost even if a later flight triggers an alert. Engine 14 had zero false calls over 7,650 negative decisions. This observation is not a guarantee on future equipment.

## Matched comparison and originality

All 30 retrospective matches were feasible after including additions under the joint limit. At one total false alarm per method across the full replay, adaptive retained 17,490 true calls against 17,475 for fixed 25%, with first losses of 40 versus 42. The two first-warning gains occurred on engine 14 alone. The exact two-sided engine sign test gave p=1 with one non-tie. The unweighted temperature level performed better at these retrospective cutoffs (17,600 true calls, 33 first losses). Test labels set these ROC cutoffs, so they cannot serve as deployment thresholds.

[Prior ESREL research](https://rpsonline.com.sg/proceedings/esrel2023/pdf/P101.pdf) already evaluates T48 and T50 for degradation indicators. The proposed study contribution is a paired audit of how shared alarm limits affect additions, withdrawals and first-warning loss under partial inspection. The operational ablation attributes no incremental benefit to switching here. Priority and statistical superiority have not been established. Before further testing, require an explicit acceptable first-warning loss criterion and compare the pooled model and temperature indicator on new engines with broader operating profiles.

## Reproduction

Use the verified DS02 file and dependencies from Experiment 154. The check compares the retain and guard outputs to 154 and verifies all 720 condition rows. Rates in CSV files are fractions. The sign table uses p=1 by convention for zero informative pairs.

~~~sh
python experiments/exp155.py ../exp154_DS02.h5
python experiments/exp155_check.py
~~~
