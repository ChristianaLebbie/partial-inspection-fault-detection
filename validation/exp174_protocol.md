# 174 | Advisory and urgent decisions

Retain 173 current alerts as the minimum warning level. Original first urgent calls from 165 remain the benchmark. Primary escalation uses a separate logistic discriminator of RUL 0–30 versus 31–45 trained only within 45 flights of failure. Use the three scheduled logits and phase, plus 171 trailing features. Standardize and fit L2 C=0.1 on 46–55. Condition on the time window for training only. Base models use 1–45. No true RUL, unit identity or future observations as decision inputs.

On 56–65, require escalation score strictly above the largest nonurgent candidate score as a conservative transfer buffer. Include controls using the same cutoff approach on 173 risk alone and the new discriminator at a 1% budget. Evaluate on previously studied 66–90. No cutoff selected from evaluation. A candidate below escalation stays advisory. Silence otherwise.

Success requires at most seven urgent false alarms per 772 nonurgent flights and urgent status on all 25 original first flights simultaneously. Count any warning separately. Report all advisory-only calls in 0–30, 31–45 and >45 windows, total missed engines and timing. A 31–45 advisory is a time-window proxy, not a verified degradation diagnosis.
