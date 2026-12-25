"""A decision based on strictly historical first inspections."""
import numpy as np
from pfi.history import past_features

def persistent(last,previous,age,positive=False):
    strong=(last>=3)&(previous>=3)
    if not positive:
        strong |= (last<=-3)&(previous<=-3)
    return strong & (age>=1) & (age<=5) & np.isfinite(last+previous)

def history_arrays(x,u,order):
    h=past_features(x,u,order,stats=('last','lag2','stale'))
    return [h[[s+'_'+c for c in x]].to_numpy(float) for s in ('last','lag2','stale')]

def choose(x,groups,arrays,train,target,initial):
    observed=x.iloc[train].to_numpy(float)
    med=np.nanmedian(observed,axis=0)
    scale=np.maximum(np.nanmedian(abs(observed-med),axis=0),np.maximum(.01*abs(med),1e-9))
    assert np.isfinite(scale).all()
    last,lag,age=[t[target] for t in arrays]
    z=(last-med)/scale
    ok=persistent(z,(lag-med)/scale,age)
    score=np.where(x.iloc[target].isna().to_numpy() & np.isfinite(z),abs(z),-np.inf)
    members=np.array([x.columns.isin(cols) for cols in groups.values()])
    price=np.array([[len(set(b)-set(a)) for b in groups.values()] for a in groups.values()])
    peaks=np.column_stack([score[:,mask].max(1) for mask in members])
    eligible=(peaks==peaks.max(1,keepdims=True))&(price[initial[target]]>0)
    prior=np.where(eligible,price[initial[target]],999).argmin(1)
    assert (prior!=initial[target]).all()
    winner=np.where(members[prior],score,-np.inf).argmax(1)
    rows=np.arange(len(target))
    use=ok[rows,winner] & np.isfinite(score[rows,winner])
    return prior,use
