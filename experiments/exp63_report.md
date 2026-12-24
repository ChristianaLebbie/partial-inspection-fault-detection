# Experiment 63 — choosing the second inspection

**Decision.** The adaptive method consistently improved hidden-fault recall over the three planned acquisition controls on this benchmark. It passed eight of ten planned bounds. The visible-fault safeguard remains unconfirmed on both schedules, so the joint criterion failed.

## Matched comparison

AI4I-PMDI, 120 systems, 10 seeds on each of two schedules, 100 grouped test folds. Each follow-up rule acquires one further group. The redistribution control permutes adaptive purchases among records sharing an initial group in the same fold, preserving the exact counts of each sensor purchased. The initial detector alone receives no second visit. All reported visibility categories were assigned before acquisition.

| Schedule | Method | Hidden recall % | Visible recall % | False alarms per 100 healthy | Added readings per case |
|---|---|---:|---:|---:|---:|
| Random | First only | 19.08 | 82.79 | 0.749 | 0 |
| Random | Training-selected fixed | 64.48 | 83.96 | 0.668 | 1.863 |
| Random | Uniform | 60.76 | 84.64 | 0.695 | 1.668 |
| Random | Redistributed | 52.96 | 84.15 | 0.716 | 1.425 |
| Random | Adaptive | 82.44 | 83.96 | 0.728 | 1.425 |
| Rotating | First only | 18.15 | 84.32 | 0.717 | 0 |
| Rotating | Training-selected fixed | 65.02 | 86.88 | 0.731 | 1.899 |
| Rotating | Uniform | 59.01 | 86.51 | 0.708 | 1.669 |
| Rotating | Redistributed | 51.39 | 86.88 | 0.726 | 1.403 |
| Rotating | Adaptive | 81.02 | 85.13 | 0.727 | 1.403 |

## Uncertainty and decision

Simultaneous approximate 95% intervals from 2,000 paired system resamples condition on the fitted predictions. Compared with the training-selected fixed rule, gains in hidden recall were 17.95 percentage points [9.87, 26.04] and 16.00 [7.37, 24.62] for random and rotating inspection. Compared with redistribution at identical sensor counts, gains were 29.47 [21.61, 37.33] and 29.63 [22.21, 37.05]. Mean adaptive false-alarm rates had upper bounds of 0.965 and 0.959 per 100 healthy cases.

Visible recall relative to first only changed by +1.16 points [−1.61, +3.93] and +0.82 [−1.08, +2.71]. Both lower bounds fell below −1. This does not establish harm. It leaves insufficient evidence to rule out the specified loss. Visible recall also trailed some two-visit controls. The method cannot be claimed to dominate on all metrics.

A post-hoc check retained every first alarm and added second alarms. This prevents first-alarm losses by construction, but raised false alarms to 1.260 and 1.219. Do not deploy this combination. A prospective test should allocate a single budget between existing and new alerts on separate calibration machines and freeze both thresholds before testing on an independent cohort.

## Exploratory comparison with stronger alternatives

After seeing early results, we replayed the detector and checked that it reproduced the original scores. We evaluated all eight deterministic mappings from first to second group. Each code lists the follow-up for A, B and C in order. CAA maximizes sensor coverage and attained the highest mean hidden recall among fixed mappings. Adaptive inspection exceeded it by 8.30 points [2.24, 14.35] under random inspection and 7.56 [1.52, 13.60] under rotation. CAA acquired about 2.33 new readings per case, compared with 1.42 and 1.40 for adaptive inspection.

Removing history only from the selection model reduced hidden recall by 5.89 points [2.19, 9.59] and 5.57 [1.60, 9.55]. It also raised the mean number of new readings to 1.83 and 1.87. The strongest evidence for a distinct contribution is that history helped choose the next measurement even though the final detector used no historical inputs. These intervals cover 18 secondary contrasts simultaneously within a separate exploratory analysis. They do not replace independent confirmation.

## Reproduction

Run python experiments/queue63.py on Windows followed by python experiments/exp63_verify.py. For the secondary analysis run python experiments/queue63_controls.py, python experiments/exp63_compare.py and python experiments/exp63_retention.py. The queues resume completed seeds. Run the primary queue first. The individual scripts also accept random or rotating and a seed for training. Local source data and regenerated predictions are required. Only aggregate results are published.

[Protocol](exp63_protocol.md) · [Primary intervals](../results/exp63_paired.csv) · [Secondary analysis](../results/exp63_secondary.csv) · [Prior work and limitations](exp63_prior_work.md)
