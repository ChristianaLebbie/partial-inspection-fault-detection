# Experiment 70 | Does learned acquisition beat a cheap follow-up?

**Decision: no consistent advantage.** This external dataset is a retrospective feasibility pilot. It does not satisfy the [two-site protocol](review_57_69/protocol.md). Do not count cycles as independent machines or reuse this test set as confirmation.

## Dataset screening

- Selected [UCI 447, Helwig, Pignanelli and Schütze](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), [underlying study](https://doi.org/10.1109/I2MTC.2015.7151267). Parallel channels and graded pump leakage allow paired replay. A single hydraulic rig supplies no independent machine split. A pump condition label cannot specify which sensor subset is sufficient.
- Shortlisted [Paderborn bearing data](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download) for a bearing-held-out replication. Synchronized current and vibration with operating measurements, 26 damaged and six healthy bearing states. Split by bearing before segmenting. Six healthy references limit calibration precision. Repeated traces cannot establish independent site performance or visibility. Screened only.
- Neither source provides blinded adjudication of sufficient sensor sets. Seek engineering review before labeling visibility, with unknown cases retained. No new operator data acquired.

## Replay

Use Python 3.11 with project dependencies. Download the [original ZIP](https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip) outside Git. Run `python experiments/exp70_hydraulic.py PATH_TO_ZIP` from the repository root. The script checks the source hash and writes [16 aggregate rows](../results/exp70_hydraulic.csv).

Target weak or severe internal pump leakage versus none. Other component conditions may coexist, so a negative means no pump leakage only. All 2,205 cycles in file order, first 1,323 fitting, next 441 calibration, last 441 evaluation. Split label counts inspected for feasibility. The two schedules reuse the same 246 positive and 195 negative cycles. Use cycle means and simulated groups 0 pressure/flow, 1 pressure/motor power/vibration, 2 flow/vibration/temperature. Each extra channel costs one unit regardless of sampling rate. No actual procurement cost measured.

Adapted 69 with 66 cross-fitted targets, 67 prior rule and common residual alarm budget. Use 21-cycle blocks for inner grouping and reset last-seen first readings at block boundaries. Blocks are arbitrary, not machine IDs. All follow-ups use only new channels after a negative initial decision. Thresholds use 277 leakage-negative calibration cycles. Retain first alarms by union. One random schedule and one rotation on the rig, with no inference across machines. Added cheapest eligible group (lowest index for ties) after reviewing the original seven arms. Treat that comparison as exploratory.

| Schedule | Policy | Additional detections | Extra readings | Yield per 1,000 | False alarms / 195 |
|---|---|---:|---:|---:|---:|
|Random|Learned|9|290|31.03|5|
|Random|Per-sensor gain|9|314|28.66|5|
|Random|Cheapest|9|286|31.47|6|
|Rotation|Learned|29|460|63.04|1|
|Rotation|Per-sensor gain|29|367|79.02|1|
|Rotation|Cheapest|29|319|90.91|1|

All arms retained all initial alerts. Learned recall was 232/246 and 239/246. By first group it was 82/90, 68/70, 82/86 under random and 76/82, 81/82, 82/82 under rotation. These are group counts, not visible-fault recall. Equal counts need not imply identical cases.

## Consequences for the three claims

1. **Protection.** Random first-stage false alarms already reached 5/195, above one per 100. With mandatory retention, final false alarms are bounded below by first-stage false alarms. No follow-up selector can repair this failure. Require a separate first-stage calibration check on new machines before testing the router. The rotating point estimate of 1/195 alone cannot certify the population limit.
2. **Superiority.** The cheapest rule saved 141/460 readings under rotation with equal detection and false alarm counts. Under random it saved four readings but added a false alarm. The learned rule ties maximum coverage in rotating cost. Its positive training target rewards score, even if neither choice changes an alarm. Test expected additional threshold crossings per extra channel against cheapest on untouched equipment, with nested calibration and a false-alarm constraint. Do not tune on this holdout.
3. **Novelty.** [Loss-based acquisition](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) and [two-stage industrial sensing](https://doi.org/10.3390/s26165065) are prior art. The useful result here is a counterexample to assuming improved score selection implies greater detection yield. Neither this example nor the elementary retention bound establishes algorithmic novelty. A future claim needs a direct matched comparison with prior methods and independent evidence that threshold-aware routing adds value over minimum cost.
