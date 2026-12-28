"""Paired engine comparison of switching versus matched score blends."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,threadpool_limits,names)

from exp108 import draws_ap,set_num_threads


from scipy.special import expit
from sklearn.model_selection import GroupKFold

pairs=[('routed',k) for k in ('equal','constant','equal_bonus','constant_bonus','flag_only')]
pairs += [('unshifted',k) for k in ('equal','constant')]

def blend(s,b,w):
    # Stable log odds of a probability mixture.
    if w==0: return s
    if w==1: return b
    def logp(x,y):
        return np.logaddexp(np.log1p(-w)-np.logaddexp(0,-x),np.log(w)-np.logaddexp(0,-y))
    return logp(s,b)-logp(-s,-b)

def select(ds,obs,mode,idx,train_x,p):
    s=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
    b=np.full(len(s),np.nan)
    for tr,va in GroupKFold(5).split(s,groups=ds.unit):
        assert not np.intersect1d(ds.unit[tr],ds.unit[va]).size
        early=tr[ds.order[tr]<=40]
        stats=obs.iloc[early].groupby(mode[early])
        f,_=inputs(obs,mode,ds.unit,stats.mean(),stats.std())
        fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(f[tr],ds.y[tr])
        b[va]=fallback.decision_function(f[va])
        take=np.isin(idx,tr)
        h=LogisticRegression(max_iter=1000).fit(train_x[take],ds.y[idx[take]])
        s[idx[~take]]=h.decision_function(train_x[~take])
    assert np.isfinite(b).all()
    grid=pd.DataFrame([dict(weight=j/20,source_ap=ap(ds.y,blend(s,b,j/20))) for j in range(21)])
    grid.to_csv(r/'exp127_source.csv',index=False)
    weight=min(grid.itertuples(),key=lambda t:(-t.source_ap,abs(t.weight-.5),t.weight)).weight
    print('Source weight',weight,flush=True)
    return weight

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
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        weight=select(ds,obs,mode,idx,train_x,z['p'])
    reference=pd.read_csv(r/'exp121_masks.csv').set_index(['cohort','seed'])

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
    rows,summary=[],[]
    for i,(raw,u,y) in enumerate(cohorts):
        name=(list(names)+['fd004','fd004_test','fd002_test'])[i]
        n=int(u.max()+1)
        assert np.array_equal(np.unique(u),np.arange(n))
        w=np.vstack([np.ones(n,int),np.random.default_rng(127000+i).multinomial(n,np.full(n,1/n),20000)])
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

            b=fallback.decision_function(f)
            ii,xx=design(p,t,u)
            s=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
            s[ii]=history.decision_function(xx)
            shift=2.*flag
            eq=blend(s,b,.5)
            const=blend(s,b,weight)
            unshifted=np.where(flag,b,s)
            pred=dict(sequential=s,reduced=b,unshifted=unshifted,routed=unshifted+shift,
                      equal=eq,constant=const,equal_bonus=eq+shift,constant_bonus=const+shift,
                      flag_only=s+shift,logit_mean=(s+b)/2,logit_fixed=(1-weight)*s+weight*b)
            row=dict(cohort=name,seed=seed,engines=n,flags=int(flag.sum()),weight=weight)
            cache=[]
            for k,v in pred.items():
                row[k]=ap(y,v)
                if k in ('sequential','reduced','logit_mean','logit_fixed'): continue
                draws=next((d for z,d in cache if np.array_equal(z,v)),None)
                if draws is None:
                    draws=draws_ap(v,y,u,w)
                    assert np.isfinite(draws).all()
                    cache.append((v,draws))
                boot[k]=boot.get(k,0)+draws/count
            for k in ('sequential','routed','unshifted','flags'):
                assert abs(row[k]-reference.loc[(name,seed),k])<1e-10
            rows.append(row)
        g=pd.DataFrame(rows[-count:])
        for method,k in pairs:
            q=2.5/(8*len(pairs))
            low,high=np.percentile(boot[method]-boot[k],[q,100-q])
            summary.append(dict(cohort=name,method=method,control=k,score=g[method].mean(),
                reference=g[k].mean(),gain=(g[method]-g[k]).mean(),lower=low,upper=high))
        print(name,g.routed.mean(),g.equal.mean(),g.constant.mean(),flush=True)
    pd.DataFrame(rows).to_csv(r/'exp127_masks.csv',index=False)
    pd.DataFrame(summary).to_csv(r/'exp127_summary.csv',index=False)

if __name__=='__main__':
    set_num_threads(2)
    with threadpool_limits(limits=1):
        main()
