"""Matched empirical 1% false alarms and separate fixed review budgets."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,threadpool_limits,names)

def review(score,y,u,n,tie):
    order=np.lexsort((tie,-score))
    k=int((y==0).sum()//100)
    stop=np.flatnonzero(y[order]==0)[k]
    selected=order[:stop]
    pos=selected[y[selected]==1]
    assert len(selected)-len(pos)==k
    counts=np.bincount(u[pos],minlength=n)
    workload=len(y)//100
    top=order[:workload]
    return dict(fp=k,negatives=int((y==0).sum()),positives=int(y.sum()),
                eligible=len(np.unique(u[y==1])),alerts=stop,tp=len(pos),
                caught=int((counts>0).sum()),reviews=workload,
                useful=int(y[top].sum()),unique_hits=len(np.unique(u[top[y[top]==1]])),
                cutoff_tie=int(score[order[stop-1]]==score[order[stop]])),counts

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
    offsets=[]
    for prefix in ('exp113','exp113_proxy'):
        grid=pd.read_csv(r/f'{prefix}_source.csv')
        offsets.append(grid.loc[grid.source_ap.idxmax(),'offset'])
    assert offsets==[0,.25]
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
            n=w.shape[1]
            tie=np.random.default_rng(seed+i).permutation(len(y))
            stats={}
            for method,values in dict(stack=p,learned=previous,proxy=np.where(flag,previous,previous-offsets[1]),fixed=fixed).items():
                metrics,counts=review(values,y,u,n,tie)
                stats[method]=counts
                rows.append(dict(batch=batch,cohort=name,schedule=seed,method=method,
                                 average_precision=ap(y,values),**metrics))
            draws[name].append(np.stack([stats['fixed']-stats[k] for k in ('stack','learned','proxy')]))
        print(seed,flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(r/f'exp114_{batch}.csv',index=False)
    tests=[]
    for i,name in enumerate(names):
        raw,u,y,w=cohorts[i]
        denom=w@np.bincount(u,weights=y)
        assert np.all(denom>0)
        deltas=(w@np.mean(draws[name],axis=0).T)/denom[:,None]
        for j,other in enumerate(('stack','learned','proxy')):
            low,high=np.quantile(deltas[1:,j],[.025/30,1-.025/30])
            tests.append(dict(batch=batch,cohort=name,other=other,gain=deltas[0,j],low=low,high=high))
    return tests

if __name__=='__main__':
    with threadpool_limits(limits=1):
        pd.DataFrame(main(104)+main(103)).to_csv(r/'exp114_tests.csv',index=False)
