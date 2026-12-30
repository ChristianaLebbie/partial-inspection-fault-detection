# Experiment 158 | Can confirmation protect the first warning?

**Conclusion.** The 32-warning net deficit disappeared in the retrospective comparison at identical false-alarm counts. That gain did not transfer to thresholds calibrated without the evaluated engines. Keep the distinction explicit. These are exploratory replays on the same 707 engines, not new failures.

## Where the losses came from

Of 3,191 first correct original warnings, Experiment 157 lost 87 alerts preserved by fixed 25% weighting and preserved 55 that fixed weighting lost. FD002 accounted for 57 losses and 19 rescues. On FD002, mean absolute disagreement between the two uncalibrated expert log odds was 0.49 on the losses and 1.73 on the rescues. Selecting the larger margin can favour disagreement. The proposed consensus score subtracts one quarter of the raw absolute disagreement from the larger calibrated margin. An ordered-weight comparator gives 75% to the higher calibrated margin and 25% to the lower. This differs from a fixed 25% specialist weight because either expert can rank first.

## Same false alarms in each cell

Using the original 157 false-alarm counts in each fleet, schedule and corruption condition, we selected the most permissive retrospective threshold under each budget. Scores tied at the boundary stayed together. Methods unable to match every cell are identified by exact_count in the summary. All four below exactly matched 5,755 false alarms and passed the 1% limits overall, at 31–45 cycles and above 45 cycles in all 120 cells. The highest near-window rate for ordered weighting was 0.9901%.

| Rule | First lost | True urgent calls | Net true calls versus fixed |
|---|---:|---:|---:|
| Fixed 25% |596|138036|0|
| Experiment 157 |628|139893|1857|
| Consensus |593|140522|2486|
| Ordered weights |593|141000|2964|

Ordered weighting recovered 50 of the 87 specific losses, retained 36 of the 55 rescues, lost five previously preserved by both and rescued nine previously missed by both. Relative to 157, 59 first warnings were saved and 24 lost, giving a net 35 (exploratory 95% interval 14 to 57). Of 4,736 true calls recovered by 157 over fixed, 3,574 remained recovered. The total gain increased by 1,107 (341 to 1,853). This is not preservation of every individual gain.

| Fleet | Ordered minus fixed true calls | First warnings saved, net |
|---|---:|---:|
| FD001 |38|0|
| FD002 |1754|−16|
| FD003 |562|2|
| FD004 |610|17|

The aggregate difference against fixed was 2,964 true calls (1,930 to 4,094) and three first warnings (−23 to 27). Resampling used 10,000 whole-engine draws within fleets. Intervals condition on fitted predictions and cutoffs and do not adjust for reviewing multiple methods. Replays are correlated. The ordered rule was added after looking at the consensus results. This comparison uses test labels to match rates and cannot validate live thresholds.

## Engine-blocked thresholds

Five folds excluded each scored engine from calibration. Each method used maximum negative margins from other engines on the same schedule. These rates were not matched. All rows passed 120/120.

| Rule | False alarms | First lost | True urgent calls |
|---|---:|---:|---:|
| Fixed 25% |1436|2199|75972|
| Experiment 157 |1515|2047|89426|
| Consensus |1513|2121|85299|
| Ordered |1487|2138|83727|
| Either fixed or endpoint margin |1695|2026|90360|

The last rule improved on 157 by 21 first warnings and 934 true decisions at the cost of 180 additional false alarms. It matched only 119 of the 120 retrospective budgets exactly and did not achieve the matched objective. The blocked and retrospective results cannot be combined into one claim. The summary's four event-overlap columns always refer to the retrospective 157 warning sets.

## Originality and reproduction

[Ordered weighted averaging in classifier fusion](https://www.cs.ox.ac.uk/vasile.palade/papers/IJCIBSB.pdf) predates this study. The simpler ordered comparator beat the raw-disagreement penalty on matched true calls and tied first losses. The defensible research question concerns the trade-off between preserving individual early warnings and increasing repeated detections, and how this trade-off changes when thresholds transfer. The evidence does not establish a new fusion algorithm or universal superiority.

Use the Experiment 151 local replay cache. Run python experiments/exp158.py ../exp151_cache followed by python experiments/exp158_check.py. The audit mode is retrospective. The scripts reproduce Experiment 157 controls, using its existing score convention and exact matching procedure. All published outputs are aggregate.
