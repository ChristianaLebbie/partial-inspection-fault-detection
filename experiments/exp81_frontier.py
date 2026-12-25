"""Sensitivity to the allowed nominal risk. Diagnostic only, not model selection."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom
root=Path(__file__).resolve().parents[1]/'results'
rows=[]
with np.load(root/'predictions'/'exp81_local.npz') as z:
    cal,neg,pos=z['cal'],z['neg'],z['pos']
    for name in ['exp79','context','joint','weighted_joint','complete_joint','blend','complete_mix']:
        values=z[name].max(1)
        base=np.sort(values[cal,0])
        for target in [.0025,.005,.0075,.01,.0125,.015,.02]:
            k=int(binom.ppf(.05,len(base),target))
            if binom.cdf(k,len(base),target)>.05:
                k-=1
            assert k>=0 and binom.cdf(k,len(base),target)<=.05
            cut=base[-k-1]
            rows.append(dict(model=name,nominal_risk=target,k=k,cutoff=cut,
                fp=sum(values[neg,0]>cut),early=sum(values[pos,2]>cut),lead6=sum(values[pos,3]>cut)))
d=pd.DataFrame(rows)
results=pd.read_csv(root/'exp81_results.csv').query("scope=='either'").set_index('model')
for name,g in d.groupby('model'):
    assert g.fp.is_monotonic_increasing and g.early.is_monotonic_increasing
    row=g[g.nominal_risk==.01].iloc[0]
    assert row.fp==results.at[name,'fp'] and row.early==results.at[name,'strictly_before']
d.to_csv(root/'exp81_frontier.csv',index=False)
print(d.query("model=='weighted_joint'"))
