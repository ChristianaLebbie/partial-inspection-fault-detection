"""Reconstruct calibration-row order from Experiment 64. No test labels in cutoffs."""
import numpy as np
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]
base=root/'results'
previous=pd.read_csv(base/'exp64_external_metrics.csv')
rows=[]
effects={}
for k in range(1,5):
    fd=f'FD00{k}'
    train=np.loadtxt(root/'data'/'cmapss'/f'train_{fd}.txt')
    test=np.loadtxt(root/'data'/'exp64_external'/f'test_{fd}.txt')
    ids=train[:,0].astype(int)
    normal=(ids%5==0)&(np.bincount(ids)[ids]-train[:,1]>30)
    raw=np.vstack([train[normal],test])
    _,group=np.unique(np.c_[raw[:,2].round(),raw[:,3].round(2),raw[:,4].round()],axis=0,return_inverse=True)
    cal,te=np.split(group,[normal.sum()])
    for s in ['random','rotating']:
        with np.load(base/'predictions'/f'exp64_{fd}_{s}.npz') as z:
            y,u,p,c,cut=[z[x] for x in ['y','unit','scores','normal','cut']]
        assert len(cal)==len(c) and np.array_equal(u,test[:,0]+1000)
        def decide(t):
            return (p[:,0]>t[:,0])|(p[:,4]>t[:,1])
        limits=np.tile(cut[[5,4]],(len(y),1))
        old=decide(limits)
        tmp=previous.query("domain==@fd and schedule==@s and method=='adaptive'").iloc[0]
        assert np.isclose(old[y==1].mean(),tmp.recall) and np.isclose(100*old[y==0].mean(),tmp.FA_per100)
        for g in np.unique(te):
            idx=cal==g
            if idx.sum()>=500:
                limits[te==g]=[np.quantile(c[idx,j],q,method='higher') for j,q in [(0,.996),(4,.9975)]]
        new=decide(limits)
        rows.append([fd,s,len(np.unique(te)),old[y==1].mean(),new[y==1].mean(),100*old[y==0].mean(),100*new[y==0].mean(),(old!=new).sum()])
        units,idx=np.unique(u,return_inverse=True)
        n=len(units)
        w=np.vstack([np.ones(n),np.random.default_rng(6500+k).multinomial(n,np.ones(n)/n,2000)])
        for label,mask,value in [('gain_pp',y==1,new.astype(int)-old),('FA_per100',y==0,new)]:
            effects[fd,s,label]=100*(w@np.bincount(idx[mask],weights=value[mask],minlength=n))/(w@np.bincount(idx[mask],minlength=n))
arr=np.array(list(effects.values()))
assert np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['domain','schedule','metric'])
r['estimate']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
r['pass']=np.where(r.metric=='gain_pp',r.lower>0,r.upper<=1)
r.to_csv(base/'exp65_regime_bounds.csv',index=False)
df=pd.DataFrame(rows,columns=['domain','schedule','regimes','pooled_recall','local_recall','pooled_FA','local_FA','changed'])
df.to_csv(base/'exp65_regimes.csv',index=False)
print(df.round(4).to_string(index=False))
print(r.groupby('metric')['pass'].sum())
