"""Retrospective FD001 censoring sensitivity check using frozen Experiment 109."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,boot,threadpool_limits,names,read)
from sklearn.linear_model import Ridge

from exp107 import trends
from exp108 import draws_ap,set_num_threads
from exp107 import protect
from scipy.special import logit

from exp109 import safeguard

def main(batch):
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        idx,train_x=design(z['p'],ds.order,ds.unit)
    history=LogisticRegression(max_iter=1000).fit(train_x,ds.y[idx])
    mode=ds.meta['settings'][:,0].round().astype(int)
    obs=apply_schedule(ds.X,random_mix(ds,100),ds.groups)[stable+watch]
    early=ds.order<=40
    stats=obs.loc[early].groupby(mode[early])
    mu,sd=stats.mean(),stats.std()
    observed=apply_schedule(ds.X,random_mix(ds,100),ds.groups)
    groups=observed.loc[early].groupby(mode[early])
    mean,std=groups.mean(),groups.std()
    assert np.isfinite(mean.values).all() and (std>0).all().all()
    signals=trends(observed,mode,ds.unit,mean,std)
    rul=ds.meta['rul'][idx]
    near=(rul>=10)&(rul<=50)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=100))
    ridge.fit(np.column_stack([train_x,signals[idx]])[near],(30-rul[near])/4)
    limits=np.quantile(ds.order[ds.meta['rul']==30],[.90,.95])
    print('FD002 limits',limits,flush=True)
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    models,lo,hi=fit()

    raw=np.loadtxt(root/'cmapss/train_FD001.txt')
    u=raw[:,0].astype(int)-1
    left=np.bincount(u)[u]-raw[:,1]
    y=(left<=30).astype(int)
    rng=np.random.default_rng(110)
    terminal=np.loadtxt(root/'exp64_external/RUL_FD001.txt')
    for _ in range(10000):
        cut=rng.permutation(terminal)
        if np.all(np.bincount(u)>cut):
            break
    keep=left>=cut[u]
    assert len(np.unique(u[keep]))==100 and len(np.unique(u[keep & (y==1)]))==25
    np.testing.assert_array_equal(np.sort(cut),np.sort(terminal))
    w=np.vstack([np.ones(100,np.int32),np.random.default_rng(110000+batch).multinomial(
        100,np.full(100,.01),50000).astype(np.int32)])
    rows=[]
    draws=[]
    i,name=0,'fd001'
    ref=pd.read_csv(r/('exp106_schedules.csv' if batch==104 else 'exp106_replication_schedules.csv')).set_index(['cohort','schedule'])
    old=pd.read_csv(r/('exp107_schedules.csv' if batch==104 else 'exp107_replication_schedules.csv')).set_index(['cohort','schedule'])
    for seed in range(batch*1000,batch*1000+20):
        with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
            data=dict(z)
        expected=np.random.default_rng(seed).choice(list(ds.groups),len(data['g']),p=[1/len(ds.groups)]*len(ds.groups))
        np.testing.assert_array_equal(expected,data['g'])
        ix=data['panel']==i
        t=data['t'][ix]
        np.testing.assert_array_equal(raw[:,0],data['ids'][ix]-1000*i)
        np.testing.assert_array_equal(raw[:,1],t)
        vals={k:data[k][ix][None,:] for k in 'pchsg'}
        obs=masked(raw,vals['g'][0],ds)
        f,flag=inputs(obs,raw[:,2].round().astype(int),u,mu,sd)
        x,p=test_features(vals,0,u,t)
        base=rule(x[:,0],x[:,5],models['full'].decision_function(np.clip(x,lo,hi)),True)
        score=np.where(flag,fallback.decision_function(f),base)
        a,b=ap(y,p),ap(y,score)
        previous=revise(history,p,t,u,score,flag)
        c=ap(y,previous)
        np.testing.assert_allclose([a,c],ref.loc[(name,seed),['stack','exp105']].values,rtol=0,atol=1e-10)
        frame=pd.DataFrame(raw[:,5:],columns=[f'm{k}' for k in range(1,22)])
        observed=apply_schedule(frame[ds.X.columns],vals['g'][0],ds.groups)
        signals=trends(observed,raw[:,2].round().astype(int),u,mean,std)
        original,plain=protect(ridge,p,t,u,previous,flag,signals)
        assert abs(ap(y,original)-old.loc[(name,seed),'full'])<1e-10
        revised=safeguard(original,p,t,flag,limits)

        stack,model,labels,ids=p[keep],revised[keep],y[keep],u[keep]
        rows.append(dict(batch=batch,schedule=seed,stack=ap(labels,stack),model=ap(labels,model)))
        draws.append(draws_ap(model,labels,ids,w)-draws_ap(stack,labels,ids,w))
    d=pd.DataFrame(rows)
    d.to_csv(r/f'exp110_{batch}_schedules.csv',index=False)
    delta=d.model-d['stack']
    m=np.mean(draws,axis=0)
    assert len(m)==50000 and np.isfinite(m).all() and len(d)==20
    low,high=np.quantile(m,[.005,.995])
    return dict(batch=batch,engines=100,positive_engines=25,cycles=int(keep.sum()),
                resamples=len(m),stack=d['stack'].mean(),model=d.model.mean(),
                gain=delta.mean(),lower=low,upper=high,wins=int((delta>0).sum()))

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        summary=pd.DataFrame([main(batch) for batch in (104,103)])
        print(summary.to_string(index=False))
        summary.to_csv(r/'exp110_summary.csv',index=False)
