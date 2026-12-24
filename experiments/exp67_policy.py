"""Route based solely on fitting statistics and strictly past first readings."""
import numpy as np

def prior_choice(x,history,groups,train,target,initial,cost):
    observed=x.iloc[train].to_numpy(float)
    med=np.nanmedian(observed,axis=0)
    mad=np.nanmedian(abs(observed-med),axis=0)
    denom=np.maximum(mad,np.maximum(abs(med)*.01,1e-9))
    assert np.isfinite(denom).all()
    prev=history[['last_'+s for s in x.columns]].iloc[target].to_numpy(float)
    z=abs(prev-med)/denom
    z[~np.isfinite(z) | x.iloc[target].notna().to_numpy()]=-np.inf
    scores=np.column_stack([z[:,x.columns.isin(cols)].max(1) for cols in groups.values()])
    start=initial[target]
    best=scores.max(1)
    price=cost[start].copy()
    price[(scores!=best[:,None])|(price==0)]=999
    choice=price.argmin(1)
    assert (choice!=start).all()
    return choice,best>=3
