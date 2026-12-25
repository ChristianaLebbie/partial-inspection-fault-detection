"""Score the locked residual-budget rule. No test labels in routing or calibration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]/'results'
pred=base/'predictions'

def calibrate(x):
    assert np.isfinite(x).all()
    first=np.quantile(x[:,0],.993,method='higher')
    keep=x[:,0]<=first
    spent=int((~keep).sum())
    cap=len(x)*8//1000
    quota=cap-spent
    assert 0<=quota<keep.sum()
    remaining=x[keep,1:]
    cutoff=np.sort(remaining,axis=0)[-1-quota]
    old=np.quantile(x[:,1:],.9975,axis=0,method='higher')
    used=(remaining>cutoff).sum(0)
    assert np.all(spent+used<=cap)
    return first,cutoff,old,spent,cap,used

def score(domain,s,seed,rows,ledger,effects):
    engine=domain>0
    ds=f'FD00{domain}' if engine else 'AI4I'
    stem=f'exp64_{ds}_{s}' if engine else f'exp69_base_{s}_{seed}'
    with np.load(pred/(stem+'.npz')) as z:
        y,u,p,a,i=[z[key] for key in ['y','unit','scores','actions','first' if engine else 'initial']]
        if engine:
            names=['fixed','uniform','matched','learned']
            folds=np.zeros(len(y),int)
            normals=[z['normal']]
            cuts=z['cut'][None,:]
            cost=np.array([5,4,5])[a]
        else:
            names=list(z['methods'][1:])
            assert names==['log_gain','per_sensor','brier','learned','prior','hybrid']
            folds,h,v,cuts=z['fold'],z['hidden'],z['visible'],z['cuts']
            normals=[z[f'normal{k}'] for k in range(5)]
            a=a[:,1:]
            cost=np.array([[0,1,2],[2,0,1],[3,1,0]])[i[:,None],a]
            assert np.array_equal(z['alarm'][:,0],p[:,0]>cuts[folds,0])
    assert np.isfinite(p).all() and np.all(i[:,None]!=a) and np.all(cost>0)
    assert len(np.unique(np.c_[u,folds],axis=0))==len(np.unique(u))
    first=p[:,0]>cuts[folds,0]
    out=np.zeros_like(a,bool)
    for k,normal in enumerate(normals):
        fc,rc,old,spent,cap,used=calibrate(normal)
        np.testing.assert_allclose(np.r_[fc,old],cuts[k,:-1],rtol=0,atol=1e-12)
        idx=folds==k
        out[idx]=p[idx,1:]>rc
        for j,m in enumerate(names):
            ledger.append([ds,s,seed,k,m,len(normal),cap,spent,cap-spent,used[j],fc,rc[j],old[j]])
    j=names.index('learned')
    union=p[:,j+1]>cuts[folds,j+1]
    floor=union&(p[:,j+1]>=.90)
    methods={m:(out[:,idx],idx) for idx,m in enumerate(names)}
    methods.update(floor=(floor,j),union=(union,j))
    units,ids=np.unique(u,return_inverse=True)
    n=len(units)
    w=np.vstack([np.ones(n),np.random.default_rng(6900+domain).multinomial(n,np.ones(n)/n,2000)])
    def total(x):
        return w@np.bincount(ids,weights=x,minlength=n)
    rates={}
    fa={}
    hidden={}
    decisions={}
    healthy=total(y==0)
    for name,(candidate,idx) in methods.items():
        flag=first|candidate
        decisions[name]=flag
        added=flag&~first
        tp=added&(y==1)
        fp=flag&(y==0)
        price=cost[:,idx]*(~first)
        assert not np.any(first&~flag) and not price[first].any()
        rates[name]=1000*total(tp)/total(price)
        fa[name]=100*total(fp)/healthy
        if not engine:hidden[name]=100*total(flag&h)/total(h)
        rows.append([ds,s,seed,name,len(y),int(y.sum()),first.sum(),int(y[first].sum()),
                     tp.sum(),fp.sum(),price.sum(),rates[name][0],fa[name][0],flag[y==1].mean(),
                     None if engine else flag[h].mean(),None if engine else flag[v].mean(),
                     None if engine else first[v].mean(),int((first&~flag).sum())])
    assert np.all(~decisions['floor']|decisions['union'])
    np.savez_compressed(pred/f'exp69_decisions_{ds}_{s}_{seed}.npz',first=first,**decisions)
    ref='fixed' if engine else 'log_gain'
    comparisons={'yield_vs_floor':rates['learned']-rates['floor'],
                 'yield_vs_'+ref:rates['learned']-rates[ref],
                 'FA_reduction_vs_union':fa['union']-fa['learned'],'FA_per100':fa['learned']}
    if not engine:comparisons['hidden_gain_pp']=hidden['learned']-hidden['floor']
    for label,val in comparisons.items():
        effects.setdefault((ds,s,label),[]).append(val)

def run():
    rows,ledger,effects=[],[],{}
    for domain in range(5):
        for s in ['random','rotating']:
            for seed in ([6410] if domain else range(6900,6905)):
                score(domain,s,seed,rows,ledger,effects)
    df=pd.DataFrame(rows,columns='domain schedule seed method rows positives first_alarms first_tp added_tp false_alarms readings yield_per_1000 FA_per100 recall hidden visible initial_visible lost_first'.split())
    df.to_csv(base/'exp69_metrics.csv',index=False)
    pd.DataFrame(ledger,columns='domain schedule seed fold method healthy cap spent quota used first_cut residual_cut union_cut'.split()).to_csv(base/'exp69_calibration.csv',index=False)
    means=df.groupby(['domain','schedule','method']).mean(numeric_only=True).drop(columns='seed')
    means.to_csv(base/'exp69_means.csv')
    arr=np.array([np.mean(a,axis=0) for a in effects.values()])
    assert np.isfinite(arr).all() and len(arr)==42
    se=arr[:,1:].std(axis=1,ddof=1)
    c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
    r=pd.DataFrame(list(effects),columns=['domain','schedule','metric'])
    r['estimate']=arr[:,0]
    r['lower']=arr[:,0]-c*se
    r['upper']=arr[:,0]+c*se
    r['passed']=np.where(r.metric=='FA_per100',r.upper<=1,r.lower>0)
    r.to_csv(base/'exp69_paired.csv',index=False)
    print(r.groupby('metric').passed.agg(['sum','count']))
    print(means.xs('learned',level='method')[['added_tp','yield_per_1000','FA_per100','hidden','visible']].round(4))
if __name__=='__main__':run()
