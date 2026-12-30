# Experiment 157 | When a single weight discards useful warnings

Local exploratory follow-up. The primary first-warning endpoint does not establish superiority. The strongest evidence concerns repeated true decisions. Keep these separate in any submission.

## DS02

Retain an existing or proposed urgent warning if either the pooled or specialist score exceeds its own schedule-specific maximum among negative calibration candidates. Calibration used engines 18 and 20. We also solved the inequalities for every convex log-odds weight w between zero and one. For a candidate to pass, its pooled margin plus w times the difference in slopes must be positive against each negative calibration candidate. Intersection gives an interval of admissible weights. Endpoints and intervening intervals cover all distinct fixed-rule outcomes to numerical precision under this calibration rule.

| Confirmation | True calls | First losses / 90 | False alarms |
|---|---:|---:|---:|
| Fixed 25% |16314|77|0|
| Best fixed true count |16342|77|0|
| Either endpoint |16422|77|0|
| Any admissible weight |16422|77|0|
| Either endpoint without switching additions |16408|77|0|

The simpler endpoint rule matched the full interval rule. Gains against 25% were 41, 39 and 28 on units 11, 14 and 15. Median warning delay remained three flights. All 30 conditions passed. Of the 108 additional true calls versus 25%, 98 came from fewer withdrawals and 10 from additional recoveries. The simpler temperature level preserved one more first warning than the endpoint rule. Three engines cannot establish superiority (two-sided sign p=0.25 for three gains). These are the same three test engines examined in 154–156.

## C-MAPSS transfer check

On the same 707 engines used earlier, five folds exclude all schedules of a scored engine from its own calibration. Thresholds are schedule-specific maximum negative candidate scores. Both new and retained warnings must qualify. The specialist here is the source model of Experiment 151. All methods met 1% overall and in each time window across 120 conditions. The endpoint rule had 1,515 false alarms versus 1,436 for fixed 25%, with 2,047 versus 2,199 first losses. These conservative thresholds sacrificed substantial sensitivity.

For the separate retrospective comparison we used the maximum of the two margins and matched all six rules by false-alarm counts within every condition. All had 5,755 total false alarms. The test labels used to match operating points cannot be used for deployment.

| Endpoint rule minus fixed 25% | Additional true calls | Additional first warnings preserved |
|---|---:|---:|
| FD001 |−373|−8|
| FD002 |1514|−38|
| FD003 |396|−2|
| FD004 |320|16|
| Total |1857|−32|

Descriptive 95% intervals from 10,000 paired engine resamples within fleets were 726 to 3,077 true calls and −65 to 0 first warnings. Against equal weighting the gain of 1,091 true calls had an interval from −409 to 2,183. The intervals condition on existing predictions and cutoffs, without selection or multiplicity adjustment. The false-alarm limits are empirical and cannot be generalized to all equipment. No repeat was treated as a new engine.

## Contribution to investigate

[Classifier combination](https://machine-learning.martinsewell.com/ensembles/Kittler1998.pdf), [time-sensitive event scoring](https://papers.nips.cc/paper_files/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf) and [sensor accommodation](https://ntrs.nasa.gov/api/citations/19920001799/downloads/19920001799.pdf) have prior art. Neither using either warning nor measuring delay is by itself a new method. The proposed paper question is whether the admissible weight interval can identify when an apparent gain in repeated diagnoses conceals loss of the first warning under partial inspection. The interval added no predictive gain over the endpoint rule on DS02. A focused review is not proof of priority.

For a confirmatory study, predefine first-warning retention as primary and delay and repeated decisions as secondary. Freeze the methods and calibration policy. Test on previously unused engines with a prespecified cost for late alerts. Include endpoint, thermal, 25%, equal and no-switch controls. Report operating and retrospective matched rates separately. No additional reuse of these engines can establish external replication.

Run experiments/exp157.py with the verified DS02 file, experiments/exp157_transfer.py with the Experiment 151 cache directory, then experiments/exp157_check.py. Results are in results/exp157_*.csv.
