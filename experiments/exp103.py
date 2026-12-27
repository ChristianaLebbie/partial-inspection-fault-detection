"""Run after exp103_fit or use --follow to score each file as it arrives."""
import sys,time,zipfile
from scipy.stats import binomtest
from exp102 import (np,pd,r,load_cmapss,random_mix,apply_schedule,stable,watch,
                    inputs,masked,make_pipeline,StandardScaler,LogisticRegression,
                    fit,names,test_features,rule,ap,boot,threadpool_limits)

def read(seed):
    path=r/'predictions'/('exp101_transfer.npz' if seed==101100 else f'exp103_{seed}.npz')
    for _ in range(300):
        try:
            with np.load(path) as z:
                return dict(z)
        except (FileNotFoundError,zipfile.BadZipFile,EOFError,ValueError):
            if '--follow' not in sys.argv:
                raise
            time.sleep(2)
    raise TimeoutError(path)

def main():
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    mode=ds.meta['settings'][:,0].round().astype(int)
    obs=apply_schedule(ds.X,random_mix(ds,100),ds.groups)[stable+watch]
    early=ds.order<=40
    stats=obs.loc[early].groupby(mode[early])
    mu,sd=stats.mean(),stats.std()
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    models,lo,hi=fit()
    prior=pd.read_csv(r/'exp102_switch_scores.csv').set_index('cohort')
    cohorts=[]
    for i,name in enumerate(names):
        file=root/f'cmapss/train_{name.upper()}.txt' if i<2 else root/'exp96_mirror.txt' if i==2 else root/f'exp64_external/test_{name[:5].upper()}.txt'
        raw=np.loadtxt(file)
        u=raw[:,0].astype(int)-1
        n=int(u.max()+1)
        final=np.zeros(n) if i<3 else np.loadtxt(root/f'exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
        rng=np.random.default_rng(103100+i)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),5000).astype(np.int32)])
        cohorts.append((raw,u,y,w))
    rows=[]
    draws={k:[] for k in names}
    for seed in [101100,*range(103000,103020)]:
        data=read(seed)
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
            if seed==101100:
                np.testing.assert_allclose([a,b],prior.loc[name,['stack','full']].values,rtol=0,atol=1e-12)
                continue
            rows.append(dict(cohort=name,schedule=seed,stack=a,full=b,delta=b-a,switched=flag.sum()))
            draws[name].append(boot(score,y,u,w)-boot(p,y,u,w))
        print('Verified and scored',seed,flush=True)
    d=pd.DataFrame(rows)
    tests=[]
    for i,name in enumerate(names):
        group=d[d.cohort==name]
        m=np.mean(draws[name],axis=0)
        assert np.isfinite(m).all() and len(group)==20
        low,high=np.quantile(m,[.005,.995])
        wins=int((group.delta>0).sum())
        trials=int((group.delta!=0).sum())
        p=min(1.,5*binomtest(wins,trials).pvalue) if trials else 1.
        tests.append(dict(cohort=name,engines=cohorts[i][3].shape[1],stack=group['stack'].mean(),
                          full=group.full.mean(),delta=group.delta.mean(),lower=low,upper=high,
                          wins=wins,nonties=trials,adjusted_sign_p=p))
    print(pd.DataFrame(tests).to_string(index=False))
    d.to_csv(r/'exp103_schedules.csv',index=False)
    pd.DataFrame(tests).to_csv(r/'exp103_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
