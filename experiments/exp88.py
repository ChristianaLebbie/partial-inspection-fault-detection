"""From repo root, supply directory containing official validation CSVs."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binom,binomtest

def cutoff(s,base,y):
    protected=s[y & base]
    k=int(binom.ppf(.05,y.sum(),.02))-1
    if k<0 or not len(protected):
        return -1.
    assert binom.cdf(k,y.sum(),.02)<=.05
    return min(np.sort(np.where(base[y],s[y],np.inf))[k],
               np.quantile(protected,.1,method='lower'),np.quantile(s,.8,method='lower'))

def upper(k,n):
    return binomtest(int(k),int(n),alternative='less').proportion_ci(.99).high

def report(dataset,y,base,s,cuts,fraction):
    rows=[]
    for name,c in cuts.items():
        stop=s<c
        pred=base & ~stop
        tp,fp=int(pred[y].sum()),int(pred[~y].sum())
        lost=int((stop&base&y).sum())
        removed=int((stop&base&~y).sum())
        p,n=int(y.sum()),int((~y).sum())
        rows.append(dict(rule=name,cut=c,positive=p,negative=n,tp=tp,fp=fp,lost=lost,removed=removed,
            stopped=stop.sum(),saved=stop.mean()*fraction,recall=tp/p,fpr=fp/n,
            loss_upper=upper(lost,p),fpr_upper=upper(fp,n),recall_lower=1-upper(p-tp,p),
            alarm_p=2.**(-removed),cost_p=binom.sf(int(stop.sum())-1,p+n,.1/fraction)))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv('results/exp88_'+dataset+'.csv',index=False)

def blocks(path):
    tail=None
    for f in pd.read_csv(path,chunksize=30000,dtype='float32'):
        f=pd.concat([tail,f],ignore_index=True)
        last=f.vehicle_id==f.vehicle_id.iloc[-1]
        tail=f[last].copy()
        yield f[~last]
    yield tail

def extract(path,fleet=None):
    rng=np.random.default_rng(88002)
    pieces=[]
    seen=set()
    for a in blocks(path):
        a=a.sort_values(['vehicle_id','time_step'])
        ids=a.vehicle_id.to_numpy(dtype=int)
        assert not seen.intersection(ids)
        seen.update(ids)
        t=a.time_step.to_numpy()
        x=a.iloc[:,2:].to_numpy()
        assert x.shape[1]==105
        dt=np.r_[np.nan,np.diff(t)]
        dt[np.r_[True,ids[1:]!=ids[:-1]]]=np.nan
        delta=np.diff(x,axis=0,prepend=x[:1])/np.where(dt>0,dt,np.nan)[:,None]
        if fleet is None:
            take=np.flatnonzero(~a.vehicle_id.duplicated(keep='last'))
            y=np.zeros(len(t),bool)
        else:
            meta=fleet.loc[ids]
            gap=meta.length_of_study_time_step.to_numpy()-t
            y=meta.in_study_repair.eq(1).to_numpy() & (gap>=0) & (gap<=48)
            fit=meta.part.to_numpy()==0
            ok=gap>=0
            sample=np.flatnonzero(ok&fit&(y|(rng.random(len(y))<.05)))
            pool=np.flatnonzero(ok&~fit)
            picks=pd.Series(rng.random(len(pool))+y[pool],index=pool).groupby(ids[pool]).idxmax()
            take=np.r_[sample,picks.to_numpy(dtype=int)]
        pieces.append((ids[take],y[take],np.column_stack([t[take],dt[take],x[take,:52],
                       delta[take,:52],x[take,52:],delta[take,52:]]).astype('float32')))
    return tuple(np.concatenate(v) for v in zip(*pieces))

def main(folder):
    from xgboost import XGBClassifier
    root=Path('data/scania')
    fleet=pd.read_csv(root/'train_tte.csv').set_index('vehicle_id').sort_index()
    assert len(fleet)==23550 and fleet.index.is_unique
    fleet['part']=0
    fleet.iloc[np.random.default_rng(88001).permutation(len(fleet)), -1]=np.repeat([0,1,2],[14130,4710,4710])
    ids,y,x=extract(root/'train_operational_readouts.csv',fleet)
    part=fleet.loc[ids].part.to_numpy()
    fit=part==0
    assert len(set(ids[~fit]))==sum(~fit)
    def train(k):
        return XGBClassifier(n_estimators=160,max_depth=5,learning_rate=.07,n_jobs=2,
            random_state=88001,tree_method='hist').fit(x[fit,:k],y[fit])
    prefix,full=train(106),train(212)
    alarm=np.quantile(full.predict_proba(x[(part==1)&~y])[:,1],.995,method='higher')
    b=part==2
    q=prefix.predict_proba(x[b,:106])[:,1]
    base=full.predict_proba(x[b])[:,1]>alarm
    cuts=dict(full=-1.,minimum=q[y[b]].min(),confidence=.15,budget=cutoff(q,base,y[b]))
    print('locked',alarm,cuts,flush=True)
    path=folder/'validation_operational_readouts.csv'
    assert path.stat().st_size==215593159
    assert list(pd.read_csv(path,nrows=0))==list(pd.read_csv(root/'train_operational_readouts.csv',nrows=0))
    v,_,a=extract(path)
    assert len(set(v))==len(v)==5046 and not set(v).intersection(fleet.index)
    labels=pd.read_csv(folder/'validation_labels.csv').set_index('vehicle_id').class_label
    assert labels.index.is_unique and set(labels.index)==set(v) and set(labels)<=set(range(5))
    pd.DataFrame([dict(fit_rows=sum(fit),alarm_n=sum((part==1)&~y),stop_pos=sum(y[b]),
        protected=sum(y[b]&base),alarm=alarm,overlap=len(set(v).intersection(fleet.index)))]).to_csv(
            'results/exp88_split.csv',index=False)
    report('trucks',labels.loc[v].to_numpy()>0,full.predict_proba(a)[:,1]>alarm,
           prefix.predict_proba(a[:,:106])[:,1],cuts,53/105)

if __name__=='__main__':
    main(Path(sys.argv[1]))
