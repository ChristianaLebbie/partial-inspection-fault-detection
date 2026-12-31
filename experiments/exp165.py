"""165 | Transfer to new flight cohorts. Parse numeric buffers without unpickling."""
from pathlib import Path
from pickletools import genops
import hashlib,sys
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from threadpoolctl import threadpool_limits
from scipy.special import expit
r=Path(__file__).resolve().parents[1]/'results'

def read(path):
    raw=Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='c091077acba202e7b2bfc30226aa177db32f6a5333f0a41d15a40a70a586b5a0'
    assert len(raw)==38033635
    blocks=[a for _,a,_ in genops(raw) if isinstance(a,(bytes,bytearray)) and len(a)>100000]
    n=633875
    assert list(map(len,blocks))==[8*n,44*n,8*n]
    x=np.frombuffer(blocks[1],'<f2').reshape(22,n).T.astype(float)
    life=np.frombuffer(blocks[2],'<f8')
    assert np.isfinite(x).all() and np.isfinite(life).all()
    u,c=x[:,:2].astype(int).T
    assert np.array_equal(np.unique(u),np.arange(1,91))
    assert (np.diff(u*10000+c)>=0).all()
    d=pd.DataFrame(dict(unit=u,cycle=c,rul=life))
    g=d.groupby(['unit','cycle'])
    assert g.rul.nunique().max()==1
    f=g.rul.first().reset_index()
    print(f.groupby('unit').rul.min().value_counts().head(),len(f))
    assert (f.rul==f.groupby('unit').cycle.transform('max')-f.cycle).all()
    return x,d,f

def study(x,d,f):
    sensors=x[:,4:18]
    w=x[:,18:22]
    fit=d.unit<=45
    norm=make_pipeline(StandardScaler(),PolynomialFeatures(2),Ridge(alpha=10))
    norm.fit(w[fit],sensors[fit])
    z=pd.DataFrame(sensors-norm.predict(w)).groupby([d.unit,d.cycle]).mean().reset_index(drop=True)
    u=f.unit.to_numpy()
    train=u<=45
    cal=(u>45)&(u<=65)
    test=u>65
    y=f.rul.to_numpy()<=30
    # Exclude T24 and P24 as suspects in both groups.
    z=z.drop(columns=[0,7]).to_numpy()
    mode=f.cycle.to_numpy()%2
    obs=np.where(np.arange(12)//6==mode[:,None],z,np.nan)
    def history(span):
        h=pd.DataFrame(obs).groupby(u).ewm(span=span,adjust=False,ignore_na=True).mean()
        assert np.array_equal(h.index.get_level_values(1),np.arange(len(f)))
        return np.nan_to_num(h.to_numpy())
    fast=history(5)
    delta=fast-history(21)
    base=np.column_stack([np.nan_to_num(obs),fast,delta,mode])
    def estimate(X,mask=train):
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000))
        return clf.fit(X[mask],y[mask]).decision_function(X)
    pool=estimate(base)
    spec=np.choose(mode,[estimate(base,train&(mode==i)) for i in range(2)])
    extra=np.where(np.isnan(obs),z,0)
    current=expit(estimate(np.c_[extra,mode]))
    lev=expit(estimate(np.c_[extra,fast,mode]))
    trend=expit(estimate(np.c_[extra,fast,delta,mode]))
    def calls(idx):
        neg=idx&~y
        m=np.c_[pool,spec]
        m-=m[neg].max(axis=0)
        hi=m.max(axis=1)
        lo=m.min(axis=1)
        def margin(q):
            s=q*hi+(1-q)*lo
            return s-s[neg].max()
        o=margin(.75)>0
        maximum=hi>0
        gap=margin(.95)
        tilt=o|(maximum&(gap>0))
        ask=maximum&~tilt
        level=tilt|(ask&((current>=.75)|(lev>=.75)))
        return o,maximum,tilt,ask,level,maximum&~level,gap
    # The mixed history is the same for all acquisition controls.
    rules=dict(mean=(lev+trend)/2,minimum=np.minimum(lev,trend),
               max_score=np.maximum(lev,trend),product=lev*trend/(lev*trend+(1-lev)*(1-trend)),
               trend_only=trend)
    samples=[]
    for seed in range(163,183):
        rng=np.random.default_rng(seed)
        folds=np.array_split(rng.permutation(np.unique(u[cal])),5)
        for group in folds:
            val=np.isin(u,group)
            assert not (test&val).any()
            _,_,_,ask,_,res,gap=calls(cal&~val)
            for i in np.flatnonzero(val&~y&ask):
                samples.append([i,res[i],gap[i]])
    a=pd.DataFrame(samples,columns=['i','res','gap'])
    o,m,t,ask,l,res,gap=calls(cal)
    idx=a.i.to_numpy(dtype=int)
    residual=a[a.res==True]
    ri=residual.i.to_numpy(dtype=int)
    def above(score,selection):
        return score>score[selection].max() if len(selection) else np.zeros(len(u),bool)
    combined=l|(res&((gap>residual.gap.max())|above(trend,ri)))
    enhanced=combined|(res&above(rules['minimum'],ri))
    flags=dict(ordered=o,maximum=m,tilt=t,level=l,combined=combined,agreement=enhanced)
    for name,score in rules.items():
        flags[name]=t|(ask&above(score,idx))
        flags['residual_'+name]=l|(res&above(score,ri))
    pd.DataFrame([dict(qualifying_engines=len(np.unique(u[idx])),residual_engines=len(np.unique(u[ri])),
                       requests=int(sum(test&ask)),residual_requests=int(sum(test&res)))]).to_csv(r/'exp165_support.csv',index=False)
    print('calibration engines',len(np.unique(u[idx])),len(np.unique(u[ri])))
    # Secondary forced follow-up on every maximum call, common budget.
    # All calibration negatives are used because maximum has zero in-sample negatives.
    audit=[]
    for name,score in dict(**rules,level=lev,current=current).items():
        threshold=score[cal&~y].max()
        flagged=m&(score>threshold)
        for engine in np.unique(u[test]):
            k=u==engine
            first=np.flatnonzero(k&m&y)[:1]
            audit.append([engine,name,threshold,sum(k&m),sum(k&flagged&y),sum(k&flagged&~y),
                          int(flagged[first].sum()),sum(k&m&~flagged&y),sum(k&m&~flagged&~y)])
    q=pd.DataFrame(audit,columns='engine rule cutoff visits tp fp kept lost cleared'.split())
    q.to_csv(r/'exp165_forced.csv',index=False)
    print(q.groupby('rule')[['visits','tp','fp','kept','lost','cleared']].sum())
    # Secondary no-acquisition controls on the same two base expert outputs.
    p,s=expit(pool),expit(spec)
    for label,score in dict(mean=(p+s)/2,minimum=np.minimum(p,s),
                            maximum=np.maximum(p,s),product=expit(pool+spec)).items():
        flags['direct_'+label]=score>score[cal&~y].max()
    rows=[]
    for engine in np.unique(u[test]):
        k=u==engine
        first=np.flatnonzero(k&m&y)[:1]
        for name,v in flags.items():
            assert not np.any(v&~t&~ask) or name=='maximum' or name.startswith('direct_')
            rows.append([engine,name,sum(k&y),sum(k&~y),sum(k&y&v),sum(k&~y&v),
                         len(first),int(v[first].sum()),0 if name.startswith('direct_') or name in ('maximum','ordered','tilt') else sum(k&ask),
                         sum(k&y&v&~t),sum(k&~y&v&~t)])
    b=pd.DataFrame(rows,columns='engine rule positive negative tp fp opportunities kept visits extra_tp extra_fp'.split())
    b.to_csv(r/'exp165_engines.csv',index=False)
    b['fleet']=np.where(b.engine<=80,'DS08a','DS08c')
    cols=list(b.columns[2:-1])
    a=pd.concat([b,b.assign(fleet='all')]).groupby(['fleet','rule'])[cols].sum()
    a['fpr']=a.fp/a.negative
    a.to_csv(r/'exp165_summary.csv')
    print(a.loc['all'].to_string())
    from scipy.stats import binomtest
    results=[]
    for k in ['kept','tp','fp']:
        piv=b.pivot(index='engine',columns='rule',values=k)
        for col in flags:
            delta=piv.agreement-piv[col]
            win=int((delta>0).sum())
            lose=int((delta<0).sum())
            results.append([col,k,delta.sum(),win,lose,binomtest(win,win+lose).pvalue if win+lose else 1])
    pd.DataFrame(results,columns='control metric difference higher lower p_two_sided'.split()).to_csv(r/'exp165_pairs.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2): study(*read(sys.argv[1]))

