"""Adaptive review policy at matched review capacity."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,threadpool_limits,names)

def queue(order,u,k,limit):
    pool=order[:limit]
    first=np.sort(np.unique(u[pool],return_index=True)[1])[:k]
    available=np.ones(len(pool),bool)
    available[first]=False
    selected=pool[np.r_[first,np.flatnonzero(available)[:k-len(first)]]]
    assert len(np.unique(selected))==k
    assert len(np.unique(u[selected]))==min(k,len(np.unique(u[pool])))
    return selected

def hits(indices,u,y):
    return set(u[indices[y[indices]==1]])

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
        cohorts.append((raw,u,y))
    rows=[]
    ref=pd.read_csv(r/('exp106_schedules.csv' if batch==104 else 'exp106_replication_schedules.csv')).set_index(['cohort','schedule'])
    for seed in range(batch*1000,batch*1000+20):
        with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
            data=dict(z)
        expected=np.random.default_rng(seed).choice(list(ds.groups),len(data['g']),p=[1/len(ds.groups)]*len(ds.groups))
        np.testing.assert_array_equal(expected,data['g'])
        for i,name in enumerate(names):

            raw,u,y=cohorts[i]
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
            tie=np.random.default_rng(seed+i).permutation(len(y))
            k=len(y)//100
            fixed_order=np.lexsort((tie,-fixed))
            first=fixed_order[:2*k]
            other=np.lexsort((tie,-p))[:2*k]
            union=np.r_[first,other[~np.isin(other,first)]]
            pools=dict(primary=first,stack=other,combined=union,
                       depth4=fixed_order[:4*k],matched=fixed_order[:len(union)])
            breadth=len(np.unique(u[first]))/len(np.unique(u))
            for label,threshold in [('adaptive',.5),('third',1/3),('two_thirds',2/3)]:
                pools[label]=union if breadth>=threshold else first
            baseline=hits(queue(first,u,k,len(first)),u,y)
            for method,pool in pools.items():
                selected=queue(pool,u,k,len(pool))
                found=hits(selected,u,y)
                rows.append(dict(batch=batch,cohort=name,schedule=seed,method=method,
                    breadth=breadth,pool=len(pool),reviews=k,useful=int(y[selected].sum()),
                    unique_hits=len(found),added=len(found-baseline),lost=len(baseline-found)))
        print(seed,flush=True)
    pd.DataFrame(rows).to_csv(r/f'exp116_{batch}.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for batch in (104,103):
            main(batch)
