"""Single FD002 fit, monitoring observed sensor direction reversals."""
from exp101 import (np,pd,r,load_cmapss,fit,names,rule,test_features,ap,boot,
                    StandardScaler,LogisticRegression,make_pipeline,threadpool_limits)
from pfi.schedules import apply_schedule,random_mix

stable=['m2','m3','m4','m11','m17']
watch=['m7','m12']

def masked(raw,g,ds):
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{k}' for k in range(1,22)])
    return apply_schedule(frame[ds.X.columns],g,ds.groups)[stable+watch]

def inputs(obs,mode,u,mu,sd):
    z=(obs-mu.loc[mode].reset_index(drop=True))/sd.loc[mode].reset_index(drop=True)
    def roll(cols,k):
        return z[cols].groupby(u,sort=False).rolling(k,min_periods=1)
    x=pd.concat([roll(stable,k).mean().droplevel(0) for k in (6,12,24)],axis=1)
    flag=roll(watch,12).max().droplevel(0).gt(4).any(axis=1)
    assert x.index.equals(obs.index) and flag.index.equals(obs.index)
    return x.fillna(0).to_numpy(),flag.to_numpy()

def main(exploratory=False):
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    mode=ds.meta['settings'][:,0].round().astype(int)
    obs=apply_schedule(ds.X,random_mix(ds,100),ds.groups)[stable+watch]
    early=ds.order<=40
    stats=obs.loc[early].groupby(mode[early])
    mu,sd=stats.mean(),stats.std()
    assert np.isfinite(mu.values).all() and (sd>0).all().all()
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    models,lo,hi=fit()
    prev=pd.read_csv(r/'exp101_scores.csv').set_index('cohort')
    with np.load(r/'predictions/exp101_transfer.npz') as z:
        data=dict(z)
    rows=[]
    tests=[]
    for i,name in enumerate(names):
        ix=data['panel']==i
        t=data['t'][ix]
        u=data['ids'][ix]-1000*i-1
        n=int(u.max()+1)
        vals={k:data[k][ix][None,:] for k in 'pchsg'}
        file=root/f'cmapss/train_{name.upper()}.txt' if i<2 else root/'exp96_mirror.txt' if i==2 else root/f'exp64_external/test_{name[:5].upper()}.txt'
        raw=np.loadtxt(file)
        np.testing.assert_array_equal(raw[:,0],u+1)
        np.testing.assert_array_equal(raw[:,1],t)
        obs=masked(raw,vals['g'][0],ds)
        modes=raw[:,2].round().astype(int)
        f,flag=inputs(obs,modes,u,mu,sd)
        cut=len(t)//2
        prefix,gate=inputs(obs.iloc[:cut],modes[:cut],u[:cut],mu,sd)
        np.testing.assert_allclose(prefix,f[:cut],atol=1e-10)
        np.testing.assert_array_equal(gate,flag[:cut])
        x,p=test_features(vals,0,u,t)
        anchor=np.maximum(x[:,0],x[:,5])
        old=rule(x[:,0],x[:,5],models['full'].decision_function(np.clip(x,lo,hi)),True)
        rescue=fallback.decision_function(f)
        mix=.9*anchor+.1*rescue
        scores=dict(stack=p,exp101=old,anchor=anchor,fallback=rescue,mix=mix,full=np.where(flag,rescue,mix))
        if exploratory:
            scores['full']=np.where(flag,rescue,old)
            np.testing.assert_array_equal(scores['full'][~flag],old[~flag])
        end=np.r_[np.diff(u)!=0,True]
        final=np.zeros(n) if i<3 else np.loadtxt(root/f'exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+t[end][u]-t<=30).astype(int)
        metric={k:ap(y,v) for k,v in scores.items()}
        np.testing.assert_allclose([metric['stack'],metric['exp101'],metric['anchor']],prev.loc[name,['stack','full','anchor']].values,rtol=0,atol=1e-10)
        rows.append(dict(cohort=name,engines=n,cycles=len(t),switched=flag.sum(),switch_engines=len(np.unique(u[flag])),**metric))
        rng=np.random.default_rng(102000+i)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),10000).astype(np.int32)])
        full=boot(scores['full'],y,u,w)
        for key in ['stack','exp101']:
            delta=full-boot(scores[key],y,u,w)
            assert np.isfinite(delta).all()
            tail=.025/(3 if i<3 else 2)
            lower,upper=np.quantile(delta,[tail,1-tail])
            tests.append(dict(cohort=name,control=key,delta=metric['full']-metric[key],lower=lower,upper=upper))
        print(name,metric,tests[-2],flush=True)
    stem='exp102_switch' if exploratory else 'exp102'
    pd.DataFrame(rows).to_csv(r/f'{stem}_scores.csv',index=False)
    pd.DataFrame(tests).to_csv(r/f'{stem}_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        import sys
        main(exploratory="--switch-only" in sys.argv)
