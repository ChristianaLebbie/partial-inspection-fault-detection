"""Exploratory union of existing alarm decisions. No threshold fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]/'results'
rows=[]
effects={}
for schedule in ['random','rotating']:
    for seed in range(6300,6310):
        with np.load(base/'predictions'/f'exp63_{schedule}_{seed}.npz') as z:
            h,v,y,a,u=[z[k] for k in ('hidden','visible','y','alarm','unit')]
        n,idx=np.unique(u,return_inverse=True)
        if not rows:
            w=np.vstack([np.ones(len(n)),np.random.default_rng(6304).multinomial(len(n),np.ones(len(n))/len(n),2000)])
        for j,m in enumerate(['first','fixed','uniform','matched','adaptive']):
            flag=a[:,0]|a[:,j]
            assert not np.any(a[:,0]&~flag)
            rows.append([schedule,seed,m,flag[h].mean(),flag[v].mean(),100*flag[y==0].mean(),flag[y==1].mean()])
        for m,mask,delta in [('FA_per100',y==0,flag)]+[('hidden_vs_'+name,h,flag.astype(int)-(a[:,0]|a[:,j])) for j,name in enumerate(['fixed','uniform','matched'],1)]:
            rates=100*(w@np.bincount(idx[mask],weights=delta[mask],minlength=len(n)))/(w@np.bincount(idx[mask],minlength=len(n)))
            effects.setdefault((schedule,m),[]).append(rates)
df=pd.DataFrame(rows,columns=['schedule','seed','method','hidden','visible','FA_per100','recall'])
print(df.groupby(['schedule','method']).mean().round(4))
df.to_csv(base/'exp63_retention.csv',index=False)
arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['schedule','metric'])
r['estimate']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
print(r.round(4))
r.to_csv(base/'exp63_retention_bounds.csv',index=False)
