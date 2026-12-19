# Pre-registration: confirmatory test of the inspection-aware router

Frozen: 19 December 2026, before any result of exp52 existed. Script: `experiments/exp52_confirmatory_router.py`.
Nothing in this file is changed after exp52 starts. Any later change is a new, separately labelled experiment.

## Why this file exists

The router was developed in four versions (exp46 to exp49) while looking at AI4I-PMDI, FD001 and FD002 results.
Its results on those datasets are therefore development results, not an independent test. This run fixes one method
and one protocol in advance and adds two C-MAPSS subsets (FD003, FD004) that were never used in any experiment.

## The method (one rule for every dataset)

- Expert C: XGBoost on current readings (missing left missing) plus static features.
- Expert H: XGBoost on current readings plus the last readings kept by the static evidence gate (Algorithm 1).
- Expert S: GRU with LOCF values, mask and time since each sensor was read. Setting: the one exp44 chose for this
  seed and fold where exp44 ran (AI4I-PMDI, FD001, FD002); elsewhere the fixed setting hidden 128, lr 1e-3.
- Router: logistic regression (C = 0.5) on expert logits, inspection-group one-hot and logit x group.
- SELECT (the method reported as "the router"): in each outer fold, the 3-expert or the 2-expert router, whichever
  has the higher PR-AUC on cross-fitted inner scores of the training machines. Test machines are never used.

## Protocol

- AI4I-PMDI: realistic schedules, seeds 0-9. C-MAPSS FD001-FD004 and SCANIA (2,121-truck sample): random_mix, seeds 0-2.
- 5 outer folds grouped by machine, 4 inner folds; FD002 and FD004 normalised within operating condition (training data).
- Alarm threshold: 1 false alarm per 100 normal records, from cross-fitted inner scores.

## Primary test (decided now)

SELECT against each of: AMA, evidence gate, LOCF + indicators (each in its strongest classifier family where exp41/exp44
exist, otherwise the XGBoost version), and the GRU expert. Measure: PR-AUC. Test: paired bootstrap over machines,
1,000 resamples, pooled over seeds, two-sided, alpha = 0.05, Holm correction over the comparisons within a dataset.
Confirmatory datasets: FD003 and FD004. The other datasets are reported as development results.

## Ablations (reported, not used to choose anything)

STACK (router without inspection-group terms), AVG (mean of expert logits), IA_CHS, IA_CH, each expert alone.
The question they answer: does the inspection-aware part add anything over plain stacking?

## Reported whatever the outcome

Every comparison above is reported, including those that are not significant or that go against the router.
MetroPT-3 results (exp50, exp51) are reported with both inner-fold groupings (hour, day), since they disagree.

## Addendum 1 (19 Dec 2026): equivalence tests against the GRU expert

Written before any equivalence test was computed, but AFTER the exp52 two-sided results (95% intervals) were seen;
this is stated as a limitation wherever the tests are reported.

- Question: is SELECT as good as the GRU expert, within a margin too small to matter?
- Margin: delta = 1% of the GRU expert's PR-AUC on that dataset (relative margin, the same rule on every dataset).
  Sensitivity: the result is also reported at 0.5% and 2%, so the conclusion does not hinge on one margin.
- Test: two one-sided tests (TOST) at alpha = 0.05, read from the same paired bootstrap over machines as the primary
  test (1,000 resamples, pooled over seeds): equivalent if the 90% interval of SELECT - GRU lies inside (-delta, +delta).
- Applied to every dataset (AI4I-PMDI, FD001-FD004, SCANIA sample), not only to the ties.
- Full-fleet SCANIA: the GRU is trained as a stand-alone baseline (outer folds only, no inner cross-fitting, no
  routing), with the pre-registered fixed setting of expert S (hidden 128, lr 1e-3). router_CH is compared with it by the same
  bootstrap over trucks, two-sided and TOST. Reported whatever the outcome.

## Addendum 2 (19 Dec 2026): tuned GRU on the full SCANIA fleet

Written AFTER the exp55 result (router_CH 0.0508 vs fixed-setting GRU 0.0422, p = 0.001) was seen, and before any
tuned-GRU run. Purpose: check that the exp55 win is not only the result of an untuned GRU.

- Grid (6 settings): hidden {64, 128, 256} x learning rate {1e-3, 3e-3}. The setting hidden 128, lr 1e-3 is exp55
  itself; the other five are new runs (exp56) with otherwise identical code, schedules, folds and seeds.
- Selection: in each outer fold, the setting with the highest PR-AUC on that fold's validation trucks (the 20% of
  training trucks already used for early stopping) is chosen. Test trucks are never used to choose.
- The tuned GRU's out-of-fold predictions are compared with router_CH by the same paired bootstrap over trucks,
  two-sided and TOST (0.5%, 1%, 2%). Also reported: the best single setting chosen by test score, labelled as an
  optimistic upper bound for the GRU (it uses the test data to choose and is not a fair baseline).
- Reported whatever the outcome, alongside exp55.
