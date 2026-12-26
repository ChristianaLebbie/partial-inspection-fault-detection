"""Run from repository root after Experiment 57. No refitting or test tuning."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import logit
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from pfi.data import load_ai4i,load_cmapss
from pfi.data_scania import load_scania
from pfi.schedules import random_mix
r=root/'results'
names=['SELECT','STACK_CHS','IA_CHS','IA_CH','expert_S']
def smooth(p,group,unit,time):
    idx=np.lexsort((np.arange(len(p)),time,unit))
    start=np.maximum.accumulate(np.where(np.r_[True,np.diff(unit[idx])!=0],np.arange(len(p)),0))
    end=np.maximum.accumulate(np.where(np.r_[True,(np.diff(time[idx])!=0)|(np.diff(unit[idx])!=0)],np.arange(len(p)),0))
    a=logit(np.clip(p[idx],1e-9,1-1e-9))
    u=a.copy()
    v=a.copy()
    wu=np.ones(len(a))
    wv=wu.copy()
    g=group[idx]
    previous=[g]
    for lag in range(1,5):
        j=np.maximum(0,end-lag)
        ok=end-lag>=start
        assert (time[idx[j[ok]]]<time[idx[ok]]).all()
        assert (unit[idx[j[ok]]]==unit[idx[ok]]).all()
        weight=ok*.7**lag
        u+=weight*a[j]
        wu+=weight
        for earlier in previous:
            weight*=g[j]!=earlier
        previous.append(g[j])
        v+=weight*a[j]
        wv+=weight
    inv=np.argsort(idx)
    return (u/wu)[inv],(v/wv)[inv]

@njit
def weighted_ap(group,y,ends,w):
    out=np.empty(len(w))
    for b in range(len(w)):
        total=0
        hits=0
        acc=0.
        last=0
        for i in range(len(group)):
            count=w[b,group[i]]
            total+=count
            hits+=count*y[i]
            if ends[i] and hits>last:
                acc+=(hits-last)*hits/total
                last=hits
        out[b]=acc/hits if hits else np.nan
    return out

def boot(p,y,unit,w):
    i=np.argsort(-p)
    ends=np.r_[np.diff(p[i])!=0,True]
    result=weighted_ap(unit[i],y[i],ends,w)
    assert abs(result[0]-ap(y,p))<1e-10
    return result[1:]

def main():
    detail=[]
    summary=[]
    ci=[]
    for di,row in enumerate(pd.read_csv(r/'exp57_completed_summary.csv').itertuples()):
        data=row.dataset
        ds=load_ai4i() if data=='ai4i' else load_scania(100_000,24) if data=='scania' else load_cmapss(data.upper())
        y=np.asarray(ds.y,int)
        ids,unit=np.unique(ds.unit,return_inverse=True)
        unit=unit.ravel()
        rng=np.random.default_rng(91001+di)
        w=np.vstack([np.ones(len(ids),dtype=np.int32),
            rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),2000).astype(np.int32)])
        draws=[]
        for seed in range(row.seeds):
            p={}
            for name in names:
                with np.load(r/'predictions'/f'exp57_{data}_{name}_s{seed}.npz') as z:
                    p[name]=z['p'].astype(float)
                    assert np.isfinite(p[name]).all()
                    if name=='SELECT':
                        choices=z['chosen'].tolist()
            for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,unit)):
                assert not np.intersect1d(unit[tr],unit[te]).size
                assert np.array_equal(p['SELECT'][te],p[choices[k]][te])
            if data=='ai4i':
                p['plain']=p['candidate']=p['STACK_CHS']
            else:
                groups=np.asarray(random_mix(ds,100+seed))
                p['plain'],p['candidate']=smooth(p['STACK_CHS'],groups,unit,np.asarray(ds.order))
                draws.append(np.array([boot(p[n],y,unit,w) for n in ['candidate','STACK_CHS','plain']]))
            scores={n:ap(y,s) for n,s in p.items()}
            detail.append(dict(dataset=data,seed=seed,no_gru=choices.count('IA_CH'),**scores))
        d=pd.DataFrame(detail).tail(row.seeds)
        m=d.mean(numeric_only=True)
        assert abs(m.SELECT-row.exp57_mean_SELECT_PR_AUC)<1e-9
        summary.append(dict(dataset=data,units=len(ids),folds=5*row.seeds,no_gru=d.no_gru.sum(),
            switch=m.SELECT-m.IA_CHS,interaction=m.IA_CHS-m.STACK_CHS,
            **{n:m[n] for n in p}))
        if draws:
            b=np.mean(draws,axis=0)
            assert np.isfinite(b).all()
            for i,ref in enumerate(['STACK_CHS','plain'],1):
                diff=b[0]-b[i]
                lo,l,h,hi=np.quantile(diff,[.0025,.025,.975,.9975])
                ci.append(dict(dataset=data,reference=ref,delta=m.candidate-m[ref],
                    low95=l,high95=h,low995=lo,high995=hi))
        print(data,summary[-1],flush=True)
    for name,rows in [('seeds',detail),('summary',summary),('intervals',ci)]:
        pd.DataFrame(rows).to_csv(r/f'exp91_{name}.csv',index=False)
if __name__=='__main__':
    main()
