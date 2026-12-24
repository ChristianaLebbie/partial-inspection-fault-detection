"""One additional group per record. See exp64_protocol.md."""
from exp59_fixed import (np,pd,root,sys,load_ai4i,random_mix,apply_schedule,
    hidden_mask,visible_mask,past_features,StratifiedGroupKFold,
    fit_predict,XGB,average_precision_score)
from pfi.schedules import round_robin
from xgboost import XGBClassifier

def run(schedule,seed):
    d=load_ai4i()
    y,u=d.y,d.unit
    groups=list(d.groups)
    assert groups==['A','B','C']
    sch={'random':random_mix,'rotating':round_robin}[schedule](d,seed+100)
    initial=np.array([groups.index(g) for g in sch])
    truth=np.array([dict(A=0,B=1,C=2).get(d.meta['revealing'].get(m),3)
                    for m in d.meta['mode']])
    x=apply_schedule(d.X,sch,d.groups)
    history=past_features(x,u,d.order)
    def design(view):
        t=view.copy()
        t['power_proxy']=t.rpm*t.torque
        t['thermal_gap']=t.proc-t.air
        t['load_wear']=t.torque*t.wear
        return pd.concat([t,d.static.astype(float)],axis=1)
    first=design(x)
    policy=pd.concat([first,history],axis=1)
    # pair index = excluded group. Train equally on all possible pair views.
    views=[]
    for g in groups:
        keep=set().union(*(d.groups[q] for q in groups if q!=g))
        views.append(design(d.X.where(d.X.columns.isin(keep)[None,:].repeat(len(y),0))))
    cost=np.array([[len(set(d.groups[b])-set(d.groups[a])) for b in groups] for a in groups])
    methods=['first','fixed','uniform','matched','adaptive']
    scores=np.full((len(y),5),np.nan)
    actions=np.full((len(y),5),-1,int)
    flags=np.zeros_like(scores,dtype=bool)
    folds=np.full(len(y),-1)
    cuts=[]
    params=dict(XGB,n_jobs=1)
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for k,(tr,te) in enumerate(outer.split(y,y,u)):
        inner=StratifiedGroupKFold(4,shuffle=True,random_state=seed+1)
        a,b=next(inner.split(tr,y[tr],u[tr]))
        train,cal=tr[a],tr[b]
        assert len(set(u[train])|set(u[cal])|set(u[te]))==sum(len(set(u[i])) for i in [train,cal,te])
        rng=np.random.default_rng(10*seed+k)
        route=XGBClassifier(**dict(params,n_estimators=120,max_depth=3,eval_metric='mlogloss'),random_state=seed)
        route.fit(policy.iloc[train],truth[train])
        assert np.array_equal(route.classes_,np.arange(4))
        fixed=[]
        for g in range(3):
            counts=np.bincount(truth[train[initial[train]==g]],minlength=4)[:3]
            counts[g]=-1
            fixed.append(counts.argmax())
        def choose(idx):
            start=initial[idx]
            prob=route.predict_proba(policy.iloc[idx])[:,:3].copy()
            prob[np.arange(len(idx)),start]=-1
            adaptive=prob.argmax(1)
            matched=adaptive.copy()
            for g in range(3):
                matched[start==g]=rng.permutation(adaptive[start==g])
            uniform=(start+rng.integers(1,3,len(idx)))%3
            return np.column_stack([np.array(fixed)[start],uniform,matched,adaptive])
        chosen=np.vstack([choose(cal),choose(te)])
        target=np.r_[cal,te]
        assert (chosen!=initial[target,None]).all()
        p0,_=fit_predict(first.iloc[train],y[train],first.iloc[target],seed,params)
        allp,_=fit_predict(pd.concat([v.iloc[train] for v in views]),np.tile(y[train],3),
                           pd.concat([v.iloc[target] for v in views]),seed,params)
        excluded=3-initial[target,None]-chosen
        p=np.column_stack([p0,allp.reshape(3,-1)[excluded,np.arange(len(target))[:,None]]])
        cut=np.quantile(p[:len(cal)][y[cal]==0],.993,axis=0,method='higher')
        cut[1:]=np.quantile(p[:len(cal)][y[cal]==0,1:],.9975,axis=0,method='higher')
        protect=np.quantile(p[:len(cal)][y[cal]==0,0],.996,method='higher')
        cuts.append(np.r_[cut,protect])
        assert (folds[te]==-1).all()
        folds[te]=k
        scores[te]=p[len(cal):]
        actions[te,1:]=chosen[len(cal):]
        flags[te]=scores[te]>cut
        flags[te,1:] |= scores[te,0:1]>protect
        print(schedule,seed,k+1,flush=True)
    assert np.isfinite(scores).all() and (folds>=0).all()
    h,v=hidden_mask(d,sch),visible_mask(d,sch)
    rows=[]
    for j,m in enumerate(methods):
        f=flags[:,j]
        rows.append(dict(schedule=schedule,seed=seed,method=m,PR_AUC=average_precision_score(y,scores[:,j]),
            hidden=f[h].mean(),visible=f[v].mean(),FA_per100=100*f[y==0].mean(),
            recall=f[y==1].mean(),new_sensors=cost[initial,actions[:,j]].mean() if j else 0.,
            reveal_rate=(actions[h,j]==truth[h]).mean()))
    dest=root/'results'/f'exp64_{schedule}_{seed}.csv'
    pred=dest.parent/'predictions'
    pred.mkdir(exist_ok=True)
    np.savez_compressed(pred/(dest.stem+'.npz'),scores=scores,alarm=flags,y=y,
        unit=u,fold=folds,methods=methods,hidden=h,visible=v,cuts=cuts,actions=actions,initial=initial)
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
