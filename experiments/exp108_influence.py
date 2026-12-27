"""Source-only degradation trends on frozen partial observations."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,boot,threadpool_limits,names,read)
from sklearn.linear_model import Ridge

from exp107 import trends
from exp108 import set_num_threads,draws_ap,fit_ridge,protect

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
    ridge=fit_ridge(ds,mode,early)
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    models,lo,hi=fit()
    cohorts=[]
    for i,name in enumerate(names):
        file=root/f'cmapss/train_{name.upper()}.txt' if i<2 else root/'exp96_mirror.txt' if i==2 else root/f'exp64_external/test_{name[:5].upper()}.txt'
        raw=np.loadtxt(file)
        u=raw[:,0].astype(int)-1
        n=int(u.max()+1)
        final=np.zeros(n) if i<3 else np.loadtxt(root/f'exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
        seed0=(107303 if batch==104 else 107304) if i==3 else (108100 if batch==104 else 108200)+i
        rng=np.random.default_rng(seed0)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),50000).astype(np.int32)])
        cohorts.append((raw,u,y,w))
    rows=[]
    draws={k:[] for k in names}
    ref=pd.read_csv(r/('exp106_schedules.csv' if batch==104 else 'exp106_replication_schedules.csv')).set_index(['cohort','schedule'])
    old=pd.read_csv(r/('exp107_schedules.csv' if batch==104 else 'exp107_replication_schedules.csv')).set_index(['cohort','schedule'])
    for seed in range(batch*1000,batch*1000+20):
        with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
            data=dict(z)
        expected=np.random.default_rng(seed).choice(list(ds.groups),len(data['g']),p=[1/len(ds.groups)]*len(ds.groups))
        np.testing.assert_array_equal(expected,data['g'])
        for i,name in enumerate(names):

            if i!=3: continue
            raw,u,y,w=cohorts[i]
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
            revised,plain=protect(ridge,p,t,u,previous,flag,signals)
            rows.append(dict(cohort=name,schedule=seed,stack=a,exp105=c,exp107=old.loc[(name,seed),'full'],full=ap(y,revised)))
            draws[name].append(draws_ap(revised,y,u,w)-draws_ap(p,y,u,w))
        print('Verified and scored',seed,flush=True)
    diff=np.mean(draws['fd001_test'],axis=0)
    prefix='exp108' if batch==104 else 'exp108_replication'
    expected=pd.read_csv(r/f'{prefix}_tests.csv').query("cohort=='fd001_test'").iloc[0]
    np.testing.assert_allclose(np.quantile(diff,[.005,.995]),[expected.lower,expected.upper],rtol=0,atol=1e-12)
    weights=cohorts[3][3][1:]
    final=np.loadtxt(root/'exp64_external/RUL_FD001.txt')
    losses=diff<=0
    assert losses.any()
    means=weights[losses].mean(0)
    overall=weights.mean(0)
    print(batch,losses.sum(),[(int(i+1),final[i],means[i]) for i in np.argsort(-means)[:4]])
    return pd.DataFrame(dict(batch=batch,engine=np.arange(1,len(final)+1),terminal_rul=final,
                             nonpositive_draws=int(losses.sum()),mean_count_all=overall,
                             mean_count_nonpositive=means))

if __name__=='__main__':
    set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        pd.concat([main(i) for i in (104,103)]).to_csv(r/'exp108_influence.csv',index=False)
