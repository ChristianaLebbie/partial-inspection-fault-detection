"""Bounded follow-up evaluation at matched review capacity."""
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

def follow(chosen,u,protected):
    used=set(chosen)
    output=[]
    for j in sorted(chosen,reverse=True):
        used.remove(j)
        last=j
        if u[j] not in protected:
            for k in range(j+1,min(j+6,len(u))):
                if u[k]!=u[j]:
                    break
                if k not in used:
                    last=k
        used.add(last)
        output.append(last)
    original=np.sort(chosen)[::-1]
    result=np.array(output)
    assert len(used)==len(chosen) and np.array_equal(u[result],u[original])
    return result,result-original

def main(batch,external=False):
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
    if external:
        for kind in ('train','test'):
            raw=np.loadtxt(root/('cmapss' if kind=='train' else 'exp64_external')/f'{kind}_FD004.txt')
            u=raw[:,0].astype(int)-1
            final=np.zeros(u.max()+1) if kind=='train' else np.loadtxt(root/'exp64_external/RUL_FD004.txt')
            y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
            cohorts.append((raw,u,y))
    rows=[]
    ref=pd.read_csv(r/('exp106_schedules.csv' if batch==104 else 'exp106_replication_schedules.csv')).set_index(['cohort','schedule'])
    for seed in range(batch*1000,batch*1000+(3 if batch==119 else 20)):
        with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
            data=dict(z)
        expected=np.random.default_rng(seed).choice(list(ds.groups),len(data['g']),p=[1/len(ds.groups)]*len(ds.groups))
        np.testing.assert_array_equal(expected,data['g'])
        parts=[]
        for i in (range(5,7) if external else range(5)):
            name=names[i] if i<5 else "fd004"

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
            if batch!=119: np.testing.assert_allclose([a,c],ref.loc[(name,seed),['stack','exp105']].values,rtol=0,atol=1e-10)
            fixed=np.where(flag,previous,previous-2)
            parts.append((u+1000*i,y,fixed,p))
        ids,yall,fixedall,pall=[np.concatenate(v) for v in zip(*parts)]
        assert len(np.unique(ids))==(497 if external else 618)
        for complete in (20,50,80):
            for rep in range(10):
                rng=np.random.default_rng(117000+complete*10+rep)
                sizes=[complete//3+(j<complete%3) for j in range(3)]+[(100-complete)//2]*2
                if external: sizes=[complete,100-complete]
                engines=np.concatenate([rng.choice(np.unique(part[0]),size,replace=False)
                                        for part,size in zip(parts,sizes)])
                mask=np.isin(ids,engines)
                u,y,fixed,p=[v[mask] for v in (ids,yall,fixedall,pall)]
                assert len(np.unique(u))==100
                tie=rng.permutation(len(y))
                k=len(y)//100
                f=np.lexsort((tie,-fixed))
                first=np.sort(np.unique(u[f],return_index=True)[1])
                bonus=np.zeros(len(y))
                bonus[f[first]]=1
                deep=queue(f,u,k,4*k)
                reference=hits(deep,u,y)
                rank=np.empty_like(f)
                rank[f]=np.arange(len(f))
                # Exploratory: preserve deep representatives and fill with bonus scores.
                keep=deep[np.sort(np.unique(u[deep],return_index=True)[1])]
                order=np.lexsort((tie,-(fixed+4*bonus)))
                guard=np.r_[keep,order[~np.isin(order,keep)][:k-len(keep)]]
                before=hits(guard,u,y)
                # Exploratory admission threshold selected after historical diagnostics.
                accepted=guard[~np.isin(guard,deep) & (fixed[guard]>=1)]
                restore=deep[~np.isin(deep,guard)]
                filtered=np.r_[guard[np.isin(guard,deep)],accepted]
                filtered=np.r_[filtered,restore[:k-len(filtered)]]
                row=dict(batch=batch,schedule=seed,external=int(external),complete=complete,rep=rep,budget=k)
                for method,chosen,protected in [('filtered',filtered,None),('deep',deep,None),('guard',guard,None),
                    ('follow',guard,set(u[deep])),('deep_all',deep,set()),('guard_all',guard,set())]:
                    selected,delay=(chosen,np.zeros(k,int)) if protected is None else follow(chosen,u,protected)
                    assert len(np.unique(selected))==k and delay.max()<=5 and delay.min()>=0
                    found=hits(selected,u,y)
                    row[method+'_useful']=int(y[selected].sum())
                    if method=='filtered':
                        assert reference.issubset(found)
                    row[method+'_hits']=len(found)
                    row[method+'_lost']=len(before-found)
                    row[method+'_shifted']=int((delay>0).sum())
                    row[method+'_delay']=int(delay.sum())
                rows.append(row)
        print(batch,external,seed,flush=True)
    pd.DataFrame(rows).to_csv(r/f'exp119_eval_{batch}_{int(external)}.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for batch in (119,104,103):
            main(batch)
        main(119,True)
