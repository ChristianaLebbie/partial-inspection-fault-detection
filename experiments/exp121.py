"""Experiment 121. Paired sequential comparison on archived scores."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,threadpool_limits,names)

from exp108 import draws_ap,set_num_threads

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

    cohorts=[]
    for i,name in enumerate(names):
        file=root/f'cmapss/train_{name.upper()}.txt' if i<2 else root/'exp96_mirror.txt' if i==2 else root/f'exp64_external/test_{name[:5].upper()}.txt'
        raw=np.loadtxt(file)
        u=raw[:,0].astype(int)-1
        n=int(u.max()+1)
        final=np.zeros(n) if i<3 else np.loadtxt(root/f'exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
        cohorts.append((raw,u,y))
    for kind in ('train','test'):
        raw=np.loadtxt(root/('cmapss' if kind=='train' else 'exp64_external')/f'{kind}_FD004.txt')
        u=raw[:,0].astype(int)-1
        final=np.zeros(u.max()+1) if kind=='train' else np.loadtxt(root/'exp64_external/RUL_FD004.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
        cohorts.append((raw,u,y))
    raw=np.loadtxt(root/'exp64_external/test_FD002.txt')
    u=raw[:,0].astype(int)-1
    final=np.loadtxt(root/'exp64_external/RUL_FD002.txt')
    y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
    n=len(final)
    assert n==259 and np.array_equal(np.unique(u),np.arange(n))

    cohorts.append((raw,u,y))
    rows,summary,diagnostic=[],[],[]
    for i,(raw,u,y) in enumerate(cohorts):
        name=(list(names)+['fd004','fd004_test','fd002_test'])[i]
        n=int(u.max()+1)
        assert np.array_equal(np.unique(u),np.arange(n))
        w=np.vstack([np.ones(n,int),np.random.default_rng(121000+i).multinomial(n,np.full(n,1/n),20000)])
        batch,count=(119,3) if i<7 else (120,5)
        boot={}
        for seed in range(batch*1000,batch*1000+count):
            with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
                ix=z['panel']==(i if i<7 else 0)
                data={k:z[k][ix] for k in z.files}
            t=data['t']
            np.testing.assert_array_equal(raw[:,0],data['ids']-1000*(i if i<7 else 0))
            np.testing.assert_array_equal(raw[:,1],t)
            vals={k:data[k][None,:] for k in 'pchsg'}
            obs=masked(raw,data['g'],ds)
            f,flag=inputs(obs,raw[:,2].round().astype(int),u,mu,sd)
            x,p=test_features(vals,0,u,t)
            base=rule(x[:,0],x[:,5],models['full'].decision_function(np.clip(x,lo,hi)),True)
            score=np.where(flag,fallback.decision_function(f),base)
            previous=revise(history,p,t,u,score,flag)
            fixed=np.where(flag,previous,previous-2)
            ii,xx=design(p,t,u)
            simple=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
            simple[ii]=history.decision_function(xx)

            routed=np.where(flag,score+2,simple)
            unshifted=np.where(flag,score,simple)
            row=dict(cohort=name,seed=seed,engines=n,positive_engines=len(np.unique(u[y==1])),flags=int(flag.sum()))
            for k,pred in dict(fixed=fixed,sequential=simple,routed=routed,unshifted=unshifted).items():
                row[k]=ap(y,pred)
                v=boot['sequential_mask'] if k in ('routed','unshifted') and not flag.any() else draws_ap(pred,y,u,w)
                if k=='sequential':
                    boot['sequential_mask']=v
                boot[k]=boot.get(k,0)+v/count
            rows.append(row)
        g=pd.DataFrame(rows[-count:])
        for k in ('sequential','routed'):
            d=boot['fixed']-boot[k]
            assert np.isfinite(d).all()
            low,high=np.percentile(d,[.3125,99.6875])
            summary.append(dict(cohort=name,engines=n,masks=count,control=k,fixed=g.fixed.mean(),
                comparator=g[k].mean(),gain=(g.fixed-g[k]).mean(),lower=low,upper=high,
                wins=int((g.fixed>g[k]).sum()),flags=g['flags'].sum()))
            print(name,k,low,high,flush=True)
        # Additional exploratory decomposition after primary analysis.
        for key in ('sequential','unshifted'):
            d=boot['routed']-boot[key]
            assert np.isfinite(d).all()
            low,high=np.percentile(d,[.15625,99.84375])
            diagnostic.append(dict(cohort=name,control=key,routed=g.routed.mean(),
                reference=g[key].mean(),gain=(g.routed-g[key]).mean(),lower=low,upper=high))
    pd.DataFrame(diagnostic).to_csv(r/'exp121_diagnostic.csv',index=False)
    pd.DataFrame(rows).to_csv(r/'exp121_masks.csv',index=False)
    pd.DataFrame(summary).to_csv(r/'exp121_summary.csv',index=False)

if __name__=='__main__':
    set_num_threads(2)
    with threadpool_limits(limits=1):
        main()
