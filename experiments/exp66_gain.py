"""Cross-fitted tree adaptation of ICLR 2024 CMI regression, equations 2–3."""
from exp59_fixed import np,pd,StratifiedGroupKFold,fit_predict,XGB
from xgboost import XGBRegressor

def policies(train,target,first,views,policy,initial,y,u,cost,seed):
    params=dict(XGB,n_jobs=1)
    base=np.full(len(y),np.nan)
    pool=np.full((len(y),3),np.nan)
    for ia,ib in StratifiedGroupKFold(3,shuffle=True,random_state=seed+2).split(train,y[train],u[train]):
        a,b=train[ia],train[ib]
        assert not set(u[a])&set(u[b])
        base[b],_=fit_predict(first.iloc[a],y[a],first.iloc[b],seed,params)
        q,_=fit_predict(pd.concat([v.iloc[a] for v in views]),np.tile(y[a],3),
                        pd.concat([v.iloc[b] for v in views]),seed,params)
        pool[b]=q.reshape(3,-1).T
    gain=np.full((len(target),3,2),-np.inf)
    for g in range(3):
        idx=train[initial[train]!=g]
        p=base[idx]
        q=pool[idx,3-initial[idx]-g]
        def loss(pred):
            return -np.log(np.clip(np.where(y[idx]==1,pred,1-pred),1e-6,1))
        for j,val in enumerate([loss(p)-loss(q),(p-y[idx])**2-(q-y[idx])**2]):
            model=XGBRegressor(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=1,
                               random_state=seed,tree_method='hist')
            model.fit(policy.iloc[idx],val)
            keep=initial[target]!=g
            gain[keep,g,j]=model.predict(policy.iloc[target[keep]])
    # Targets use only out-of-fold predictions on positive training examples.
    label=np.full(len(y),3)
    pos=train[y[train]==1]
    left=(initial[pos]+1)%3
    right=(initial[pos]+2)%3
    l=pool[pos,right]
    r=pool[pos,left]
    ties=np.random.default_rng(seed).random(len(pos))<.5
    label[pos]=np.where((l>r)|((l==r)&ties),left,right)
    assert np.isfinite(l+r).all() and (label[pos]!=initial[pos]).all()
    return label,np.c_[gain[:,:,0].argmax(1),(gain[:,:,0]/np.maximum(1,cost[initial[target]])).argmax(1),
                 gain[:,:,1].argmax(1)]
