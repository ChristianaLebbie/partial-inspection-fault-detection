# Experiment 85 — Choosing a second inspection at low false-alarm rates

**Decision.** The proposed selector met the alarm criterion but gained one net detection over the prespecified comparator. The paired result does not support superior sensitivity. Keep the fixed panel as the simple benchmark.

## What was tested

Earlier SCANIA experiments showed that adding detectors could spend too much of the alarm budget. Here we change which measurements are requested before making one decision. The [protocol](exp85_protocol.md) was committed locally as 263e724 before test evaluation. This is an internal record, not an external preregistration.

The [UCI APS benchmark](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks) describes a different fault task from Component X. It supplies static records rather than dated observation sequences. We used its official 60,000 training and 16,000 test records. No exact feature duplicates were excluded. The split provides a separate benchmark test. Truck and site independence cannot be verified. There is no history, lead-time, hidden-fault or cross-site claim here.

Every policy requests the first 34 fields and one of four additional 34-field panels. Equal counts simulate a budget. Column order may split histograms and costs are unknown. Existing missing values remain missing. For each router training record, score the correctness of each alternative at three low false-alarm operating points. Subtract the four-panel mean and predict each residual using only the first panel. Choose the highest predicted residual. Weight positive training records 20-fold for both learned policies. The log policy replaces correctness with log likelihood. Each final policy gets its own calibration cutoff using the same procedure.

## Official test

| Second inspection | Detected / 375 | Recall | False alarms / 15,625 | Rate | Adjusted upper |
|---|---:|---:|---:|---:|---:|
| Fixed 2 |314|83.73%|87|0.557%|0.734%|
| Fixed 3 |302|80.53%|84|0.538%|0.712%|
| Fixed 4, selected on development data |312|83.20%|99|0.634%|0.821%|
| Fixed 5 |315|84.00%|84|0.538%|0.712%|
| Learned log likelihood |314|83.73%|82|0.525%|0.697%|
| Proposed selector |313|83.47%|80|0.512%|0.683%|

The proposed policy gained eight and lost seven detections against fixed 4. The difference was +0.27 percentage points (97.5% paired percentile bootstrap interval −2.13 to +2.67 points, 20,000 draws). Exact two-sided McNemar p = 1.00 exceeds 0.025. One-sided exact upper bounds use 0.025/6 per rule and assume independent representative negative records. The 19 fewer false alarms are descriptive. The log selector detected one more fault than the proposed method. No post-test change to the primary comparator.

## Originality and validation boundary

[Covert et al., ICML 2023](https://proceedings.mlr.press/v202/covert23a.html) already study dynamic feature selection via conditional information. The log policy is a local comparator inspired by prediction loss, not a reproduction. The specific proposal here is to learn relative correctness across several negative-tail cutoffs for a fixed second inspection. Centering alone cannot change the ideal utility ranking because the same conditional mean is subtracted from every option. The contribution would need to come from the operating-point objective or its estimation. This test does not demonstrate an advantage over log utility. The targeted comparison cannot establish priority.

For stronger evidence, use an untouched fleet with stable machine IDs, physical sensor groups, timestamps and measured acquisition costs. Freeze a published implementation alongside fixed and log controls. Keep each truck in one split. Evaluate one schedule and one prespecified endpoint with paired truck-level inference. Do not tune on this APS test split.

## Reproduce

Use Python 3.11, NumPy, pandas, SciPy and XGBoost 3.2.0. From the repository root run `python experiments/exp85.py PATH_TO_UCI_421_ZIP` with the [official archive](https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip). The script verifies SHA-256. Run `python experiments/exp85_check.py` to verify the [aggregate results](../results/exp85.csv) without the data. Gained, lost and interval columns describe the proposed policy minus each row.
