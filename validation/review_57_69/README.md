# Experiments 57–69 | Evidence review and independent test

**Decision.** Consistent superiority across equipment remains unproven. The most promising result is higher detection yield per additional sensor reading on AI4I under matched binary training. Preservation of first alarms is a design property of the final Experiment 69 rule. It cannot guarantee high recall for visible faults missed initially. Publication-level novelty remains open.

[Independent study protocol](protocol.md) · [Comparison counts](bounds.csv) · [Input fingerprints](source_hashes.csv) · [Paired uncertainty](paired_bounds.csv)

## What changed across experiments

AP means average precision. Recall differences are percentage points. Comparisons use each study's own controls. Endpoints, training labels and decision rules changed. Counts in bounds.csv cannot be pooled into a success rate. The Experiment 62 count is retrospective. Supplements and external checks are separate.

| Study | What the evidence supports | Limit |
|---|---|---|
|57|The nested audit covered 77 runs. SELECT trailed plain stacking on four of six datasets.|FD001 and FD003 had unadjusted intervals below zero for AP differences.|
|58|Gating versus all history improved AI4I hidden recall by 2.11 points [0.46, 3.78] on a secondary endpoint.|AP gain 0.00822 spanned zero in its interval. FD003 tied and FD004 changed little.|
|59|Gating versus fixed history changed AI4I AP by 0.000114 with an interval spanning zero.|FD003 and FD004 tied exactly.|
|60|Constrained selection lost 5.79 points of hidden recall versus stacking.|The constraint did not solve the trade-off.|
|61|The protection variant lost 8.63 points of hidden recall versus stacking.|All seeds failed the target.|
|62|Age interactions produced hidden differences of −0.14 and +0.27 points, both uncertain.|Visible recall fell by 7.73 and 6.62 points.|
|63|Learned follow-up beat training-selected fixed acquisition by 17.95 and 16.00 points of hidden recall.|Visible margins failed and training used extra diagnostic labels.|
|64|Shared budgeting met 10/10 development checks. Hidden gains were 15.03 and 13.39 points.|Across 707 held-out C-MAPSS trajectories, only 2/24 recall contrasts cleared zero and 0/8 did so against fixed selection. All eight alarm checks passed. Engine proxies lacked a true visibility map.|
|65|Added cost-sensitive controls.|Supervision differed, the random-schedule visible criterion failed and rotating temperature alarms reached about 16.96 per 100 on one recording.|
|66|Matched binary labels enabled a fairer efficiency comparison.|Prior vibration led on bearings. Temporal temperature alarms fell to at most 0.06 per 100 with visible noise recall around 80%.|
|67|The hybrid beat four of five efficiency controls.|It did not beat the learned policy and tied prior selection on IMS.|
|68|Persistence had zero clear yield wins over learned selection in ten tests.|A supplementary 0.90 floor retained first alarms but added no FD003 detections. This reuses earlier evidence.|
|69|The final residual rule retained first alarms and improved hidden recall over the floor by 17.17 and 16.35 points. Yield exceeded the floor in 10/10 point estimates, with 4/10 clear gains.|Zero of eight engine comparisons established superiority over fixed selection. AI4I alarm upper bounds of 1.189 and 1.176 per 100 exceeded the target of one. Reduction versus the union rule remains uncertain.|

An unresolved historical AI4I current-only seed 0 AP difference (0.430308 in 57 versus 0.428658 in 58) warrants a pipeline check before treating those baselines as interchangeable. It does not enter the following analysis.

## Matched exploratory reanalysis

Use the same split-threshold decision rule from 66, 67 and **69 base only**. These results do not evaluate the final residual rule. Exclude 68 replays and earlier diagnostic-label policies. Each policy has identical first observations, history access, binary supervision, one follow-up group, final detector and calibration procedure with policy-specific thresholds. The learned router targets the follow-up giving a higher cross-fitted score on positive cases.

Each of five seeds and two schedules per experiment sees the same 10,000 records, 348 positives and 120 systems. The 30 configurations measure robustness to settings. They share cases and cannot count as independent replications. For each configuration compute 1,000 × (final true positives − first true positives) / extra sensor readings, including any lost detections. Average these ratios equally.

| Comparator | Mean yield | Learned minus comparator, simultaneous 95% interval | Higher learned yield |
|---|---:|---:|---:|
|Log-loss gain|7.174|+1.922 [1.233, 2.611]|30/30|
|Log-loss gain per sensor|8.136|+0.959 [0.462, 1.457]|27/30|
|Brier gain|7.068|+2.028 [1.320, 2.736]|30/30|

Learned yield averaged **9.096**. Per 10,000 records, learned versus log-loss gain used 13,867 versus 17,550 extra readings for 125.87 versus 125.83 net detections. Hidden recall averaged 74.58% versus 74.66%, a difference of −0.08 points [−1.071, 0.911]. Visible recall differed by +0.127 [−0.510, 0.765]. The hidden lower bound misses the proposed −1 point margin. Against per-sensor and Brier gain, hidden differences were +3.412 [1.486, 5.339] and −0.139 [−1.153, 0.875].

Adding hypothetical overhead of 1, 5 or 10 reading equivalents per visit across all records reduces the learned advantage over log-loss gain to 0.710, 0.108 or 0.035 [0.013, 0.057] per 1,000 equivalent units. Yield depends on prevalence and sensor cost. These are sensitivity calculations, with no measured financial savings.

[Run data](common_runs.csv) and [contrasts](common_comparisons.csv) cover 120 policy results checked against saved predictions. The paired bootstrap resamples 120 systems 5,000 times with shared draws across configurations. Maximum absolute standardized deviations cover 18 contrasts simultaneously, conditional on fitted models. These approximate intervals cannot correct for choosing promising endpoints after reviewing many experiments, retraining variation or transfer to other populations.

## Novelty assessment

[Earlier benchmark work](https://doi.org/10.58970/JSR.1258) already addresses partial visibility and history. [Classifier cascades](https://proceedings.mlr.press/v22/chen12c.html), [temporal acquisition](https://proceedings.mlr.press/v97/chang19a.html) and [loss regression for acquisition](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) precede this work. Related industrial approaches include [two-stage sensor acquisition](https://doi.org/10.3390/s26165065) and [active diagnosis](https://doi.org/10.1016/j.jprocont.2020.06.007). [Neyman–Pearson classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) also distinguishes calibration from population error control.

The candidate contribution is a testable distinction between locating a revealing group and maximizing additional detections per reading while retaining first alarms under limited alarm capacity. The review is targeted and cannot establish priority. Before submission, update the search with forward citations, map each closest method against the training target, observation history, cost denominator and alarm guarantee, and reproduce the closest feasible competitors with matched information. Report any omitted methods and reasons. Independently testing the operational benefit would strengthen evidence of utility. Priority still requires a distinct contribution relative to the closest work.

## Reproduction

From this directory run python audit.py against the repository result tables, then python test_study.py for synthetic scoring checks. Run python paired.py with NumPy, pandas and the original local prediction archives under results/predictions to regenerate the paired intervals. The archives are excluded from this release. No new models were trained. See the protocol for pilot planning and confirmation commands. Keep all participant and machine records outside the public repository.
