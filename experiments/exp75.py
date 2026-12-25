"""Truck-level simultaneous alarm calibration for SCANIA Component X."""
import sys,os
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from pfi.data_scania import GROUP_OF, DATA
import pandas as pd
import numpy as np
from scipy.stats import binom,beta
from xgboost import XGBClassifier

def rank(n,alpha,delta):
    k=int(binom.ppf(delta,n,alpha))
    while k>=0 and binom.cdf(k,n,alpha)>delta:
        k-=1
    if k<0:
        raise ValueError('Insufficient independent units')
    assert binom.cdf(k,n,alpha)<=delta<binom.cdf(k+1,n,alpha)
    return k

def upper(x,n):
    return 1. if x==n else beta.ppf(.95,x+1,n-x)

def main():
    fleet=pd.read_csv(DATA/'train_tte.csv').set_index('vehicle_id').sort_index()
    assert fleet.index.is_unique and fleet.in_study_repair.isin([0,1]).all()
    rng=np.random.default_rng(75001)
    n=len(fleet)
    split=np.empty(n,int)
    split[rng.permutation(n)]=np.repeat([0,1,2],[n*4//10,n*3//10,n-n*4//10-n*3//10])
    repaired=fleet.in_study_repair.to_numpy().astype(bool)
    end=fleet.length_of_study_time_step.to_numpy()
    path=DATA/'train_operational_readouts.csv'
    cols=pd.read_csv(path,nrows=0).columns[2:]
    groups=[[c for c in cols if c.split('_')[0] in g] for g in GROUP_OF.values()]
    assert sorted(sum(groups,[]))==sorted(cols)
    def chunks():
        for x in pd.read_csv(path,chunksize=30000,dtype={c:'float32' for c in cols}):
            u=fleet.index.get_indexer(x.vehicle_id)
            assert (u>=0).all()
            gap=end[u]-x.time_step.to_numpy()
            assert np.isfinite(gap).all()
            yield x,u,(gap>=0)&(gap<=24)&repaired[u]
    train=[]
    for x,u,hit in chunks():
        keep=(split[u]==0)&(rng.random(len(u))<.12)
        train.append(x.loc[keep,cols].copy().assign(target=hit[keep]))
    a=pd.concat(train,ignore_index=True)
    del train
    y=a.pop('target')
    print('Fitting',len(a),int(y.sum()),flush=True)
    models=[]
    for g in groups:
        m=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.07,n_jobs=1,
                        tree_method='hist',random_state=75001)
        models.append(m.fit(a[g],y))
    del a
    maxima=np.full((n,3),-1.)
    near=maxima.copy()
    counts=np.zeros(n,int)
    schedules={key:(maxima.copy(),near.copy()) for key in ['random','time_phase']}
    draw=np.random.default_rng(75002)
    for x,u,hit in chunks():
        idx=split[u]!=0
        v=u[idx]
        if not len(v): continue
        z=np.column_stack([m.predict_proba(x.loc[idx,g])[:,1] for m,g in zip(models,groups)])
        assert np.isfinite(z).all()
        np.maximum.at(maxima,v,z)
        np.maximum.at(near,v[hit[idx]],z[hit[idx]])
        for key,choice in [('random',draw.integers(3,size=len(v))),
                           ('time_phase',np.floor(x.time_step.to_numpy()[idx]).astype(int)%3)]:
            one=np.where(choice[:,None]==np.arange(3),z,-1.)
            full,window=schedules[key]
            np.maximum.at(full,v,one)
            np.maximum.at(window,v[hit[idx]],one[hit[idx]])
        np.add.at(counts,v,1)
    assert (counts[split!=0]>0).all()
    cal=(split==1)&~repaired
    neg=(split==2)&~repaired
    pos=(split==2)&repaired
    ncal=cal.sum()
    k=rank(ncal,.01,.05)
    kb=rank(ncal,.01/3,.05/3)
    t=np.sort(maxima[cal].max(1))[-1-k]
    rules={'joint':np.repeat(t,3),
           'bonferroni':np.sort(maxima[cal],axis=0)[-1-kb],
           'separate':np.sort(maxima[cal],axis=0)[-1-k],
           'empirical':np.repeat(np.sort(maxima[cal].max(1))[-1-int(.01*ncal)],3)}
    rows=[]
    for method,cut in rules.items():
        for j,name in enumerate(['A','B','C','any','random','time_phase']):
            readings,warning=schedules.get(name,(maxima,near))
            select=[j] if j<3 else [0,1,2]
            def alarm(scores):
                return (scores[:,select]>cut[select]).any(1)
            flags=alarm(readings)
            assert not (flags & ~alarm(maxima)).any()
            fp=int(flags[neg].sum())
            rows.append(dict(method=method,scope=name,fit_trucks=sum(split==0),fit_rows=len(y),
                fit_positive_rows=int(y.sum()),calibration_trucks=sum(split==1),cal_negative=ncal,
                cal_fp=sum(flags[cal]),test_negative=sum(neg),test_repaired=sum(pos),
                no_window=sum(near[pos,0]<0),fp=fp,tp=sum(alarm(warning)[pos]),
                test_readouts=sum(counts[split==2]),upper95=upper(fp,sum(neg)),
                cutoff_A=cut[0],cutoff_B=cut[1],cutoff_C=cut[2],k_joint=k,k_bonf=kb))
    df=pd.DataFrame(rows)
    df['fpr']=df.fp/df.test_negative
    df['recall']=df.tp/df.test_repaired
    df.to_csv(root/'results/exp75_trucks.csv',index=False)
    print(df[['method','scope','fp','tp','fpr','upper95','recall']].round(5).to_string(index=False))

if __name__=='__main__':
    main()
