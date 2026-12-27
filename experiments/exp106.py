"""Source-only degradation trends on frozen partial observations."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,fit,masked,test_features,
                    rule,revise,ap,boot,threadpool_limits,names,read)
from sklearn.linear_model import Ridge

def trends(observed,mode,u,mean,std):
    z=(observed-mean.loc[mode].reset_index(drop=True))/std.loc[mode].reset_index(drop=True)
    windows=[]
    for k in (12,36,72):
        a=z.groupby(u,sort=False).rolling(k,min_periods=1).mean().droplevel(0)
        assert a.index.equals(observed.index)
        windows.append(a.fillna(0).to_numpy())
    short,mid,long=windows
    return np.column_stack([short,mid,long,short-mid,short-long])

def correction(model,p,t,u,score,flag,signals):
    idx,x=design(p,t,u)
    pred=model.predict(np.column_stack([x,signals[idx]]))
    result=score.copy()
    result[idx]+=np.where(flag[idx],0.,np.tanh((pred-x[:,0])/2))
    assert np.array_equal(result[flag | (t<81)],score[flag | (t<81)])
    return result

def blend(model,p,t,u,score,flag,signals):
    idx,x=design(p,t,u)
    pred=model.predict(np.column_stack([x,signals[idx]]))
    prior=pd.Series(flag).groupby(u).cummax().to_numpy()
    result=score.copy()
    # Replace half the previous score with the local estimate, limiting extrapolation.
    step=.5*np.clip(pred-score[idx],-4,4)
    result[idx]+=np.where(prior[idx],0.,step)
    assert np.array_equal(result[prior | (t<81)],score[prior | (t<81)])
    return result

def main(exploratory=False):
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        idx,train_x=design(z['p'],ds.order,ds.unit)
    history=LogisticRegression(max_iter=1000).fit(train_x,ds.y[idx])
    reference=pd.read_csv(r/'exp105_schedules.csv').set_index(['cohort','schedule'])
    mode=ds.meta['settings'][:,0].round().astype(int)
    obs=apply_schedule(ds.X,random_mix(ds,100),ds.groups)[stable+watch]
    early=ds.order<=40
    stats=obs.loc[early].groupby(mode[early])
    mu,sd=stats.mean(),stats.std()
    observed=apply_schedule(ds.X,random_mix(ds,100),ds.groups)
    groups=observed.loc[early].groupby(mode[early])
    mean,std=groups.mean(),groups.std()
    assert np.isfinite(mean.values).all() and (std>0).all().all()
    signals=trends(observed,mode,ds.unit,mean,std)
    rul=ds.meta['rul'][idx]
    near=(rul>=10)&(rul<=50)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=100))
    ridge.fit(np.column_stack([train_x,signals[idx]])[near],(30-rul[near])/4)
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
        rng=np.random.default_rng(106100+i)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),5000).astype(np.int32)])
        cohorts.append((raw,u,y,w))
    rows=[]
    draws={k:[] for k in names}
    for seed in [101100,*range(104000,104020)]:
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
            previous=revise(history,p,t,u,score,flag)
            c=ap(y,previous)
            np.testing.assert_allclose([a,b,c],reference.loc[(name,seed),['stack','exp103','full']].values,rtol=0,atol=1e-10)
            frame=pd.DataFrame(raw[:,5:],columns=[f'm{k}' for k in range(1,22)])
            observed=apply_schedule(frame[ds.X.columns],vals['g'][0],ds.groups)
            signals=trends(observed,raw[:,2].round().astype(int),u,mean,std)
            method=blend if exploratory else correction
            revised=method(ridge,p,t,u,previous,flag,signals)
            rows.append(dict(cohort=name,schedule=seed,stack=a,exp105=c,full=ap(y,revised)))
            draws[name].append([boot(v,y,u,w) for v in (p,previous,revised)])
        print('Verified and scored',seed,flush=True)
    d=pd.DataFrame(rows)
    tests=[]
    for i,name in enumerate(names):
        group=d[d.cohort==name]
        m=np.mean(draws[name],axis=0)
        assert np.isfinite(m).all() and len(group)==20
        for j,key in enumerate(['stack','exp105']):
            low,high=np.quantile(m[2]-m[j],[.005,.995])
            diff=group.full-group[key]
            tests.append(dict(cohort=name,engines=cohorts[i][3].shape[1],control=key,
                              control_ap=group[key].mean(),full_ap=group.full.mean(),delta=diff.mean(),
                              lower=low,upper=high,wins=int((diff>0).sum())))
    print(pd.DataFrame(tests).to_string(index=False))
    stem='exp106_blend' if exploratory else 'exp106'
    d.to_csv(r/f'{stem}_schedules.csv',index=False)
    pd.DataFrame(tests).to_csv(r/f'{stem}_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        import sys
        main(exploratory="--blend" in sys.argv)
