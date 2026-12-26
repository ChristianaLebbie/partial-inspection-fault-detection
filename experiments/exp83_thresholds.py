"""Hindsight diagnostic only. Never use these evaluation outcomes to fit a threshold."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
r=Path(__file__).resolve().parents[1]/'results'
c=r/'predictions'
with np.load(c/'exp81_local.npz') as z:
    pos,neg=z['pos'],z['neg']
    s={name:z[name] for name in ['current','history','context','exp79']}
with np.load(c/'exp82_local.npz') as z:
    s['truck']=z['truck']
with np.load(c/'exp83_local.npz') as z:
    s.update({name:z[name] for name in ['rich','rank','repeat']})
# Invert the same one-sided binomial check. Do not count the diagnostic as validation.
cap=max(k for k in range(neg.sum()) if k<100 and binom.cdf(k,neg.sum(),.01)<.05/19)
rows=[]
for model,x in s.items():
    control=np.sort(x[neg,:,0].max(1))[::-1]
    timely=np.sort(x[pos,:,2].max(1))[::-1]
    # A strict cutoff below control[cap] exceeds the cap. For >=38 TP
    # every negative tied with or above the 38th positive must trigger.
    rows.append(dict(model=model,negative_cap=cap,max_early_at_cap=int((timely>control[cap]).sum()),
                     min_false_for_38=int((control>=timely[37]).sum())))
d=pd.DataFrame(rows)
assert ((d.max_early_at_cap>=38)==(d.min_false_for_38<=cap)).all()
d.to_csv(r/'exp83_thresholds.csv',index=False)
print(d.to_string(index=False))
