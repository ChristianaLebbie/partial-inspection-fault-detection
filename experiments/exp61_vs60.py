"""Paired held-out alarm differences versus the matched Experiment 60 arm."""
import numpy as np
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]/'results'
counts=[]
for seed in range(6100,6110):
    with np.load(root/f'predictions/exp61_ai4i_seed{seed}.npz') as z:
        unit=z['unit']
        if seed==6100:
            ids=unit
            idx=np.unique(ids,return_inverse=True)[1]
            n=idx.max()+1
        assert np.array_equal(ids,unit)
        names=z['methods'].tolist()
        delta=z['alarm'][:,names.index('protected')].astype(int)-z['alarm'][:,names.index('mixture60')]
        counts.append([[np.bincount(idx[m],weights=delta[m],minlength=n),np.bincount(idx[m],minlength=n)] for m in [z['hidden'],z['visible'],z['y']==0,z['y']==1]])
rng=np.random.default_rng(6101)
w=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)]).T
rows=[]
for j,key in enumerate(['hidden_pp','visible_pp','FA_per100','recall_pp']):
    a=np.array(counts)[:,j]
    obs=100*a[:,0].sum(1)/a[:,1].sum(1)
    draws=100*((a[:,0]@w)/(a[:,1]@w)).mean(0)
    assert np.isfinite(draws).all()
    lo,hi=np.quantile(draws,[.025,.975])
    rows.append(dict(metric=key,delta=obs.mean(),lower=lo,upper=hi))
print(pd.DataFrame(rows))
pd.DataFrame(rows).to_csv(root/'exp61_vs60.csv',index=False)
