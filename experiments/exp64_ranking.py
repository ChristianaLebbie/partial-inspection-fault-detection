"""Exploratory simultaneous engine-cluster intervals for stage AP."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'results'
df=pd.read_csv(base/'exp64_engine_diagnostics.csv')
effects={}
for k in range(1,5):
    fd=f'FD00{k}'
    for s in ['random','rotating']:
        with np.load(base/'predictions'/f'exp64_{fd}_{s}.npz') as z:
            y,u,p=z['y'],z['unit'],z['scores']
        units,idx=np.unique(u,return_inverse=True)
        n=len(units)
        w=np.vstack([np.ones(n,dtype=int),np.random.default_rng(6420+k).multinomial(n,np.ones(n)/n,2000)]).astype(np.int32)
        ap=[]
        for score in p.T:
            order=np.argsort(-score,kind='stable')
            ends=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
            pos=np.flatnonzero(y[order])
            last=ends[np.searchsorted(ends,pos)]
            final=np.searchsorted(pos,last,side='right')-1
            values=[]
            for block in np.array_split(w,65):
                counts=block[:,idx[order]]
                totals=counts.cumsum(1,dtype=np.int32)[:,last]
                hits=counts[:,pos]
                tp=hits.cumsum(1,dtype=np.int32)[:,final]
                values.extend((hits*tp/np.maximum(totals,1)).sum(1)/hits.sum(1))
            ap.append(np.array(values))
        np.testing.assert_allclose([x[0] for x in ap],df[(df.domain==fd)&(df.schedule==s)].score_AP,rtol=0,atol=1e-12)
        for j,m in enumerate(['first','fixed','uniform','matched']):
            effects[fd,s,m]=ap[4]-ap[j]
arr=np.array(list(effects.values()))
assert np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
critical=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['domain','schedule','comparator'])
r['gain']=arr[:,0]
r['lower']=arr[:,0]-critical*se
r['upper']=arr[:,0]+critical*se
print(r.assign(positive=r.gain>0,supported=r.lower>0).groupby('comparator')[['positive','supported']].sum())
r.to_csv(base/'exp64_engine_ranking.csv',index=False)
