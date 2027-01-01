# 173 | Continuous flight risk before evaluation

Keep the original DS08 comparison and its exact 25 first urgent flights. Reuse frozen 170 scheduled logits trained on 1–45. Train a second logistic model on all flights of 46–55, independently set a cutoff using all nonurgent flights of 56–65, evaluate 66–90. Reference alerts retain the historical 46–65 maxima. No reference alert or engine ID as input. Known evaluation cohort, exploratory only.

Primary risk uses pooled, specialist and scheduled history logits, phase, trailing means and slope features from 171 over 6, 12 and 24 flights. Standardize, then L2 logistic C=0.1. Control uses the same current logits and phase without extra trends. No extra sensor requests. Alert on every score strictly higher than the first disallowed calibration negative in descending order (floor of 1% allowed). No suppression or minimum waiting period.

Require at most 7/772 false calls AND calls at all 25 original first urgent flights. Count earlier first detections independently of exact retention, later delays, misses, urgent gains and losses, new and removed false calls. Retrospective threshold bounds for diagnosis only.
