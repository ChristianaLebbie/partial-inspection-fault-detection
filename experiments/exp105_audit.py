"""Secondary FD001 test robustness analysis."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,boot,threadpool_limits)

def main():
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
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    models,lo,hi=fit()
    prior=pd.read_csv(r/'exp102_switch_scores.csv').set_index('cohort')
    raw=np.loadtxt(root/'exp64_external/test_FD001.txt')
    u=raw[:,0].astype(int)-1
    t=raw[:,1].astype(int)
    final=np.loadtxt(root/'exp64_external/RUL_FD001.txt')
    y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
    n=len(final)
    rng=np.random.default_rng(105205)
    w=np.vstack([np.ones(n,np.int32),1-np.eye(n,dtype=np.int32),
                 rng.multinomial(n,np.full(n,1/n),5000).astype(np.int32)])
    draws=[]
    rows=[]
    for batch in (103,104):
        ref=pd.read_csv(r/f'exp{batch}_schedules.csv').query("cohort=='fd001_test'").set_index('schedule')
        for seed in range(batch*1000,batch*1000+20):
            with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
                ix=z['panel']==3
                np.testing.assert_array_equal(t,z['t'][ix])
                np.testing.assert_array_equal(u,z['ids'][ix]-3001)
                vals={k:z[k][ix][None,:] for k in 'pchsg'}
            obs=masked(raw,vals['g'][0],ds)
            f,flag=inputs(obs,raw[:,2].round().astype(int),u,mu,sd)
            x,p=test_features(vals,0,u,t)
            base=rule(x[:,0],x[:,5],models['full'].decision_function(np.clip(x,lo,hi)),True)
            score=np.where(flag,fallback.decision_function(f),base)
            revised=revise(history,p,t,u,score,flag)
            assert abs(ap(y,p)-ref.loc[seed,'stack'])<1e-10
            if batch==104:
                expected=pd.read_csv(r/'exp105_schedules.csv').query("cohort=='fd001_test'").set_index('schedule')
                assert abs(ap(y,revised)-expected.loc[seed,'full'])<1e-10
            rows.append(dict(batch=batch,schedule=seed,delta=ap(y,revised)-ap(y,p)))
            draws.append(boot(revised,y,u,w)-boot(p,y,u,w))
    d=pd.DataFrame(rows)
    summary=[]
    for key,ix in [('103',slice(0,20)),('104',slice(20,40)),('combined',slice(None))]:
        m=np.mean(draws[ix],axis=0)
        assert np.isfinite(m).all()
        delta=d.delta.iloc[ix]
        low,high=np.quantile(m[n:],[.005,.995])
        summary.append(dict(batch=key,delta=delta.mean(),wins=int((delta>0).sum()),schedules=len(delta),
                            low99=low,high99=high,drop_min=m[:n].min(),drop_max=m[:n].max(),
                            positive_drops=int((m[:n]>0).sum())))
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(r/'exp105_fd001_audit.csv',index=False)
    d.to_csv(r/'exp105_fd001_deltas.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
