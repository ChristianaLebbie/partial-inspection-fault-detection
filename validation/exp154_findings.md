# Experiment 154 | Independent DS02 transfer

**Decision.** Retain fixed 25% weighting as the minimum comparator. The adapted rule failed to show superiority, and neither rule reliably controlled false alarms on this new population. No threshold was changed after test scoring.

## Independent split and adaptation

[NASA dataset 17](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/) simulates degradation using realistic flight profiles. The [dataset paper](https://www.mdpi.com/2306-5729/6/1/5) documents the six development and three test units. The [public mirror](https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/tree/6bb6434f071ccc2c7006660941b59a5d699cc634) file matched SHA-256 47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765. The unit IDs are local to DS02. These are new simulated trajectories, not field validation. We fit on units 2, 5, 10 and 16, calibrated on 18 and 20, and scored 202 flights on test units 11, 14 and 15. Verified flight sequence and remaining life to the last cycle.

The original C-MAPSS model cannot read DS02 directly. This tests the weighting and switching design after refitting. We sampled every tenth second, regressed measured sensors on cubic operating features using training data, and averaged the residuals by flight. Each target was considered separately with six randomly inspected companion channels out of twelve. Current and past residual levels and trends support pooled and specialist logistic classifiers. Stable means the change from recent flight conditions is at most the fitting median. The specialist receives 50% of log-odds weight under stability and 25% otherwise. There are no true health inputs. See the [protocol](exp154_protocol.md).

## Frozen results

| Rule | True urgent calls | False alarms | First lost / 90 | All true warnings lost | Conditions passing / 30 |
|---|---:|---:|---:|---:|---:|
| Retain |18029|2997|0|0|1|
| Guard only |18083|3107|0|0|1|
| Confirmation alone |16519|856|72|1510|12|
| Adaptive |16573|966|72|1510|11|
| Fixed 25% |16697|950|72|1386|11|
| Fixed 50% |16523|962|74|1560|11|
| Pooled |16847|1068|64|1236|8|

A pass requires at most 1% overall, at 31–45 cycles and earlier. Adaptive passed 14 overall, 15 near and 13 early, with 11 passing all three. Its worst near rate was 18.52%. Across 17,490 negative and 19,530 positive replay decisions, adaptive cleared 2,141 false alarms and recovered 54 missed true calls relative to retention. It lost 1,510 true calls and added 110 false alarms. The 90 first opportunities repeat three engines, two targets and 15 schedules on intact readings. A downgrade does not necessarily imply permanent failure to detect.

## Matching and failure investigation

Fixed additions alone exceeded the band budget in seven conditions. All seven are recorded as infeasible (matched_fp = −1), and no claim covers the full set at matched rates. In 23 feasible conditions, each rule had exactly 10 false alarms across 10,854 negative decisions. Adaptive retained 9,784 true calls against 9,857 for fixed 25% across 11,718 positive decisions. Both lost 66 first warnings. These thresholds use test labels retrospectively. The first-warning difference was zero on every engine in both comparisons. There were no informative signs for the paired test. The reported p=1 is a convention for zero non-ties, not evidence of equivalence.

| Unit | False alarms / negatives | False alarms on unaltered readings | First lost / 30 | Recovered / added false calls |
|---|---:|---:|---:|---:|
|11|11 / 4080|0|28|15 / 11|
|14|897 / 7650|146|20|13 / 97|
|15|58 / 5760|8|24|26 / 2|

Unit 14 accounted for 92.9% of false alarms. Its mean flight altitude was 11,739 ft against 21,221–22,244 ft on the development engines. The discrepancy already occurs on unaltered readings. Operating-profile shift is a hypothesis, not a causal finding.

## Paper implications

[Earlier DS02 work](https://pure.tudelft.nl/ws/portalfiles/portal/138848617/1_s2.0_S0952197622005723_main.pdf) uses high-frequency observations and operating conditions. [Expert mixtures](https://ideas.repec.org/a/eee/reensy/v249y2024ics0951832024003119.html) and [sensor accommodation](https://ntrs.nasa.gov/api/citations/19920001799/downloads/19920001799.pdf) have precedents. The strongest result here is a diagnostic separation of the errors caused by adding warnings and withdrawing original ones. No publication-priority claim follows. Before another independent evaluation, train with broader operating profiles and jointly allocate false alarms to additions and retained calls. Keep fixed 25% as a comparator. Treat DS02 as studied from now on. Three engines cannot establish two-sided sign-test significance at 5% even with unanimous gains.

## Reproduction

With Python 3.11, h5py 3.16, NumPy, pandas, SciPy, scikit-learn and threadpoolctl, run the following from the repository root using the verified mirror file. Results are aggregate counts and rates expressed as fractions. Raw data and local dependencies are excluded.

~~~sh
python experiments/exp154.py ../exp154_DS02.h5
python experiments/exp154_check.py ../exp154_DS02.h5
~~~
