"""Post-hoc controls. Replay shared detector and check against primary scores."""
from exp64_acquire import *
from itertools import product

def run(schedule,seed):
    stem=f'exp64_{schedule}_{seed}'
    base=root/'results'
    d=load_ai4i()
    y,u=d.y,d.unit
    with np.load(base/'predictions'/(stem+'.npz')) as z:
        protected=z['scores'][:,0]>z['cuts'][z['fold'],5]
        first,fold,a,p,h,v=[z[k] for k in ['initial','fold','actions','scores','hidden','visible']]
    truth=np.array([dict(A=0,B=1,C=2).get(d.meta['revealing'].get(m),3) for m in d.meta['mode']])
    def design(view):
        t=view.copy()
        t['power_proxy']=t.rpm*t.torque
        t['thermal_gap']=t.proc-t.air
        t['load_wear']=t.torque*t.wear
        return pd.concat([t,d.static.astype(float)],axis=1)
    groups=list(d.groups)
    x=design(apply_schedule(d.X,np.array(groups)[first],d.groups))
    views=[]
    for g in groups:
        keep=set().union(*(d.groups[q] for q in groups if q!=g))
        tmp=d.X.copy()
        for col in set(tmp)-keep:tmp[col]=np.nan
        views.append(design(tmp))
    configs=list(product([1,2],[0,2],[0,1]))
    names=[''.join(groups[i] for i in c) for c in configs]+['no_history']
    actions=np.full((len(y),9),-1,int)
    alarms=np.zeros((len(y),9),bool)
    scores=np.full((len(y),9),np.nan)
    cuts=[]
    params=dict(XGB,n_jobs=1)
    for k in range(5):
        tr,te=np.where(fold!=k)[0],np.where(fold==k)[0]
        ii,jj=next(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr]))
        train,cal=tr[ii],tr[jj]
        target=np.r_[cal,te]
        route=XGBClassifier(**dict(params,n_estimators=120,max_depth=3,eval_metric='mlogloss'),random_state=seed)
        route.fit(x.iloc[train],truth[train])
        pr=route.predict_proba(x.iloc[target])[:,:3].copy()
        pr[np.arange(len(target)),first[target]]=-1
        choices=np.column_stack([np.array(configs).T[first[target]],pr.argmax(1)])
        allp,_=fit_predict(pd.concat([w.iloc[train] for w in views]),np.tile(y[train],3),
                           pd.concat([w.iloc[target] for w in views]),seed,params)
        pool=allp.reshape(3,-1).T
        replay=pool[len(cal):][np.arange(len(te))[:,None],3-first[te,None]-a[te,1:]]
        np.testing.assert_allclose(replay,p[te,1:],atol=1e-7,rtol=0)
        val=pool[np.arange(len(target))[:,None],3-first[target,None]-choices]
        cut=np.quantile(val[:len(cal)][y[cal]==0],.9975,axis=0,method='higher')
        cuts.append(cut)
        scores[te]=val[len(cal):]
        alarms[te]=(scores[te]>cut)|protected[te,None]
        actions[te]=choices[len(cal):]
    assert np.isfinite(scores).all() and (actions!=first[:,None]).all()
    cost=np.array([[0,1,2],[2,0,1],[3,1,0]])
    rows=[]
    for j,m in enumerate(names):
        f=alarms[:,j]
        rows.append(dict(schedule=schedule,seed=seed,method=m,PR_AUC=average_precision_score(y,scores[:,j]),
            hidden=f[h].mean(),visible=f[v].mean(),FA_per100=100*f[y==0].mean(),recall=f[y==1].mean(),
            new_sensors=cost[first,actions[:,j]].mean(),reveal_rate=(actions[h,j]==truth[h]).mean()))
    np.savez_compressed(base/'predictions'/(stem+'_controls.npz'),actions=actions,alarm=alarms,scores=scores,cuts=cuts,methods=names)
    dest=base/(stem+'_controls.csv')
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
