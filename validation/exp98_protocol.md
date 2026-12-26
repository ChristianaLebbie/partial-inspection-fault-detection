# Experiment 98 | FD004 population robustness

Retrospective audit of two disjoint FD004 trajectory sets, with shared training information. Use all 249 complete engines with grouped out-of-fold scores (Experiment 94, seeds 0–2) and all 248 truncated engines (Experiment 97, schedules 97000–97019). Reproduce every AP before inference. Keep the pipeline unchanged. No fresh FD004 population is claimed.

Primary endpoint remains pooled cycle AP. Compare full with ordinary and generic in each cohort using 10000 paired bootstrap resamples of whole engines, sharing engine counts across schedules, averaging AP differences across schedules. Require positive lower bounds in both cohorts for each comparator. Use 98.75% two-sided intervals for the four comparisons. Do not pool the cohorts. Report leave-one-engine-out ranges and counts as sensitivity checks.

Secondary endpoint is mean within-engine AP, equally weighting engines with both classes. This asks whether the method prioritizes the fault window within a machine, excluding engines without observable transitions. Bootstrap those paired engine differences 10000 times with separate family adjustment across four secondary comparisons. Do not use this endpoint to substitute for the primary one. Evaluate originality separately against prior work.
