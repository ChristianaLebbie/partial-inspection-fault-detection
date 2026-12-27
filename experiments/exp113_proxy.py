"""Exploratory proxy. Compare fixed and source-learned route offsets under identical routing."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,threadpool_limits,names)
from exp108 import draws_ap,set_num_threads
from exp93 import features
from sklearn.model_selection import GroupKFold

def learn(ds,obs,mode,mu,sd,train_x,idx):
    u=np.unique(ds.unit,return_inverse=True)[1].ravel()
    x,parts=features('fd002',ds,u,0)
    p=parts[0]
    _,natural=inputs(obs,mode,u,mu,sd)
    assert not natural.any()
    regular=np.full(len(u),np.nan)
    backup=regular.copy()
    for tr,va in GroupKFold(5).split(x,groups=u):
        assert not np.intersect1d(u[tr],u[va]).size
        early=tr[ds.order[tr]<=40]
        stats=obs.iloc[early].groupby(mode[early])
        f,_=inputs(obs,mode,u,stats.mean(),stats.std())
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(f[tr],ds.y[tr])
        backup[va]=model.decision_function(f[va])
        lo,hi=np.quantile(x[tr],[.005,.995],axis=0)
        clipped=np.clip(x,lo,hi)
        meta=LogisticRegression(max_iter=1000).fit(clipped[tr],ds.y[tr])
        base=rule(x[:,0],x[:,5],meta.decision_function(clipped),True)
        ok=np.isin(idx,tr)
        hist=LogisticRegression(max_iter=1000).fit(train_x[ok],ds.y[idx[ok]])
        regular[va]=revise(hist,p,ds.order,u,base,np.zeros(len(u),bool))[va]
    assert np.isfinite(regular+backup).all()
    # Exploratory proxy: largest 5% of observed route trigger statistics.
    z=(obs-mu.loc[mode].reset_index(drop=True))/sd.loc[mode].reset_index(drop=True)
    signal=z[watch].groupby(u,sort=False).rolling(12,min_periods=1).max().droplevel(0).max(axis=1)
    threshold=signal.quantile(.95)
    proxy=(signal>threshold).to_numpy()
    assert threshold<4 and proxy.any() and not natural.any()
    print('Proxy',threshold,proxy.sum(),ds.y[proxy].sum(),flush=True)
    grid=pd.DataFrame([dict(offset=b,source_ap=ap(ds.y,np.where(proxy,backup,regular-b)),
                            threshold=threshold,proxy_count=proxy.sum(),proxy_positive=ds.y[proxy].sum())
                       for b in np.arange(-8,8.01,.25)])
    grid.to_csv(r/'exp113_proxy_source.csv',index=False)
    best=grid.loc[grid.source_ap.idxmax(),'offset']
    print('Learning offset',best,flush=True)
    return best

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
    learned=learn(ds,obs,mode,mu,sd,train_x,idx)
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
    for seed in range(batch*1000,batch*1000+20):
        with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
            data=dict(z)
        expected=np.random.default_rng(seed).choice(list(ds.groups),len(data['g']),p=[1/len(ds.groups)]*len(ds.groups))
        np.testing.assert_array_equal(expected,data['g'])
        for i,name in enumerate(names):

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
            fixed=np.where(flag,previous,previous-2)
            adaptive=np.where(flag,previous,previous-learned)
            np.testing.assert_array_equal(fixed[flag],adaptive[flag])
            rows.append(dict(batch=batch,cohort=name,schedule=seed,flags=flag.sum(),
                        positives=y[flag].sum(),prior=c,fixed=ap(y,fixed),learned=ap(y,adaptive)))
            if flag.any():
                diff=draws_ap(fixed,y,u,w)-draws_ap(adaptive,y,u,w)
            else:
                assert abs(rows[-1]['fixed']-rows[-1]['learned'])<1e-10
                diff=np.zeros(50000)
            draws[name].append(diff)
        print(seed,flush=True)
    d=pd.DataFrame(rows)
    ref112=pd.read_csv(r/f'exp112_{batch}.csv')
    check=d.merge(ref112,on=['cohort','schedule'],validate='one_to_one')
    assert len(check)==len(d)==100
    np.testing.assert_allclose(check.fixed,check.offset_only,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(check.flags_x,check.flags_y)
    d.to_csv(r/f'exp113_proxy_{batch}.csv',index=False)
    summary=[]
    for name,g in d.groupby('cohort'):
        m=np.mean(draws[name],axis=0)
        assert len(g)==20 and len(m)==50000 and np.isfinite(m).all()
        low,high=np.quantile(m,[.0025,.9975])
        summary.append(dict(batch=batch,cohort=name,offset=learned,flags=g['flags'].sum(),
            positives=g.positives.sum(),prior=g.prior.mean(),fixed=g.fixed.mean(),
            learned=g.learned.mean(),gain=(g.fixed-g.learned).mean(),lower995=low,upper995=high))
    return summary

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        table=pd.DataFrame(main(104)+main(103))
        print(table.to_string(index=False))
        table.to_csv(r/'exp113_proxy_summary.csv',index=False)
