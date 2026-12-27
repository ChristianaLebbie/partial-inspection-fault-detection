# Experiment 116 | Adaptive queue protocol

Retrospective design informed by Experiment 115. Freeze before replay. Use the same 1% visit review budget K. If the fixed top 2K covers at least half the observed engines, append unseen visits from stacking's top 2K and apply the Experiment 115 queue. Otherwise retain the fixed primary queue. Broad representation is a heuristic for widespread high rankings, not evidence of true faults. No labels or cohort names in the gate.

Require no decrease in either mean distinct fault-window engines or mean useful visits per cohort and schedule set versus the fixed primary, and retain a positive coverage margin over matched stacking on both FD003 cohorts. Count any lost engines and individual losses. Compare unconditional union, matched stacking, and expanding the fixed ranking alone to 4K and to the exact union size. Report gate sensitivity at one third and two thirds separately. Reused schedules are descriptive only.
