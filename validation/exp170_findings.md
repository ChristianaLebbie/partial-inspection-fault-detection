# 170 | Operating-condition matching for first-warning protection

**Decision.** Reject the new veto. At the 1% target at most seven false alarms are allowed. The primary rule made 19, preserved 11 of 25 original first warnings and missed every urgent flight on unit 77. Unit 74 produced 15 false alarms. Units 68 and 69 each produced two.

## Comparison on 1,547 DS08 flights

| Rule | Correct urgent / 775 | False alarms / 772 | First kept | Engines detected | Accuracy | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Original 165 |582|27|25|25|85.78%|95.57%|
| High throttle 169 |558|19|13|24|84.74%|96.71%|
| Matched 170 |554|19|11|24|84.49%|96.68%|
| Scheduled match, budget |559|20|17|25|84.74%|96.55%|

Checking like operating conditions cleared eight false alarms but discarded 28 true warnings against the original. This reduced total correct decisions by 20. Recall fell from 75.10% to 71.48%. The scheduled alternative used no additional channels. The main method requires the other six retained peer channels on each of 609 original alerts, assuming synchronized samples are available. Both calibration policies yielded identical primary decisions.

## Design

Use the same training, calibration and test units as [169](exp169_findings.md). For each later observation find the five closest scheduled samples of the same engine and sensor group in flights 1 to 10. Match on standardized altitude, Mach, throttle angle and inlet temperature. Average residual differences within flights. Scheduled history uses a five-observation exponentially weighted average and the existing difference between fast and slow levels. The first ten flights supply reference data only for the new differences. No original evaluation alert occurred there. Models are logistic with standardized inputs. See the [protocol](exp170_protocol.md).

The calibration budget uses all nonurgent calibration flights. The protective setting additionally caps the cutoff to preserve first calibration alerts. Test labels determine metrics and post hoc bounds only. The DS08 engines have been examined before. This is an exploratory test on flight-level alarms, without synthetic sensor injections.

## Feasibility

Combining all ten scores reduced the retrospective minimum false alarms forced by all first warnings from 22 to 21. At most two first warnings fit a seven-alarm budget for a common rule that treats higher scores as at least as urgent in each dimension. Every triple forces at least ten false alarms. This result applies only to this score family and sample. It does not establish methodological originality. Matching did not improve the trade-off over the earlier high-throttle control. No threshold was chosen from these retrospective bounds.

## Reproduce

    python experiments/exp170.py ../exp165_verified.pkl
    python experiments/exp170_check.py

The checker reproduces all earlier controls, reconciles per-engine outcomes and independently enumerates pairs and triples.
