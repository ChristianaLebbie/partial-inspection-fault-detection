# Experiment 168 | Separating sensor errors from urgent warnings

No rule met both targets on these previously examined DS08 engines. Strict confirmation yielded 6/772 false urgency calls (0.78%) but kept only 1/25 original first warnings. It retained 472 to 476 of 775 urgent flights in the time comparison. A low false-alarm rate alone is insufficient.

## Paired sensor check

The [planned change](exp168_protocol.md) predicts individual sampled values before averaging by flight. Inputs are four operating settings and five scheduled peers. The model uses cubic polynomial ridge regression with standardization and penalty 0.1. Every fifth eligible training sample is used. Injection times, amplitudes, baseline equipment decisions and calibration split match Experiment 167.

| Variant | T30 detections / 3,628 | T30 clean flags / 769 | Ps30 detections / 3,698 | Ps30 clean flags / 778 |
|---|---:|---:|---:|---:|
| Experiment 167 |24|5|3607|418|
| Planned sample regression |17|2|3549|282|
| Exploratory recent discrepancy |39|6|3549|282|
| Exploratory six extra channels |58|9|3234|380|

The planned T30 cutoff was 12.37 residual units against a maximum injected bias of 1.89. Regression errors on clean calibration flights can overwhelm these signals. For T30 the exploratory time rule compares the discrepancy with the median of up to three preceding discrepancies and abstains at the first observation. Persistent bias can enter this history and become harder to detect. It found 12/1,538 bias, 12/1,538 drift and 15/552 intermittent errors. Ps30 uses the planned detector. Its clean flag rate fell from 53.7% to 36.2% at a loss of 58 detections. Neither detector is reliable. The additional-channel comparison also changes polynomial degree to two, so it cannot isolate the effect of the extra measurements.

## Costs of switching

Across 12 injected scenarios, replacement under the time rule corrected 211 diagnostic errors and introduced 170. It recovered 144 genuine urgent decisions and lost 143. The clean-reference first-warning count varied from 13 to 25 and false urgency counts from 17 to 53 across all scenarios including clean controls. Strict confirmation uses the highest nonurgent calibration companion score. It lost 1,423 true calls across injected replays and recovered only 16. Keep the original warnings as the reference. Do not deploy this veto.

Totals include repeated visits and scenarios on the same 25 engines. Sensor flags use measured readings as denominators. Equipment alarms use nonurgent flights. No population guarantee follows from these counts.

## Reproduction

Use the verified file described in Experiment 165 and the Experiment 167 outputs.

    python experiments/exp168.py ../exp165_verified.pkl
    python experiments/exp168_time.py ../exp165_verified.pkl
    python experiments/exp168_extra.py ../exp165_verified.pkl
    python experiments/exp168_check.py

The checks compare unmodified decisions against 167, reconcile paired gains and harms and verify the joint endpoint.
