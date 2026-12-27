"""Re-evaluate archived Experiment 104 schedules."""
import sys,time,zipfile
from scipy.special import logit
from exp102 import (np,pd,r,load_cmapss,random_mix,apply_schedule,stable,watch,
                    inputs,masked,make_pipeline,StandardScaler,LogisticRegression,
                    fit,names,test_features,rule,ap,boot,threadpool_limits)

def read(seed):
    path=r/'predictions'/('exp101_transfer.npz' if seed==101100 else f'exp104_{seed}.npz')
    for _ in range(300):
        try:
            with np.load(path) as z:
                return dict(z)
        except (FileNotFoundError,zipfile.BadZipFile,EOFError,ValueError):
            if '--follow' not in sys.argv:
                raise
            time.sleep(2)
    raise TimeoutError(path)

def age_parameters(ds):
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        source=logit(np.clip(z['p'].astype(float),1e-6,1-1e-6))
    boundary=np.asarray(ds.meta['rul'])==30
    assert len(np.unique(ds.unit[boundary]))==boundary.sum()==260
    age=np.log(ds.order[boundary].astype(float))
    slope=np.polyfit(age,source[boundary],1)[0]
    return slope,age.mean()

def adjust(score,t,flag,slope,center):
    corrected=score-slope*(np.log(np.maximum(t,60))-center)
    return np.where(flag,score,corrected)

def design(p,t,u):
    odds=logit(np.clip(p.astype(float),1e-6,1-1e-6))
    idx=np.flatnonzero(t>=81)
    assert (u[idx-80]==u[idx]).all() and (t[idx]-t[idx-80]==80).all()
    cols=[odds[idx],np.log(t[idx])]
    for lag in (1,10,20,30,50,70):
        cols.append(odds[idx[:,None]-np.arange(lag,lag+10)].mean(axis=1))
    return idx,np.column_stack(cols)

def revise(model,p,t,u,score,flag):
    idx,x=design(p,t,u)
    change=np.tanh((model.decision_function(x)-x[:,0])/2)
    out=score.copy()
    out[idx]+=np.where(flag[idx],0.,change)
    assert np.all(out[flag | (t<81)]==score[flag | (t<81)])
    return out

def main():
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    slope,center=age_parameters(ds)
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        odds=logit(np.clip(z['p'].astype(float),1e-6,1-1e-6))
    model=LogisticRegression(max_iter=1000).fit(np.c_[odds,np.log(ds.order)],ds.y)
    risk,age=model.coef_[0]
    slope=-age/risk
    print('FD002 slope, geometric center',slope,np.exp(center),flush=True)
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        idx,train_x=design(z['p'],ds.order,ds.unit)
    history=LogisticRegression(max_iter=1000).fit(train_x,ds.y[idx])
    reference=pd.read_csv(r/'exp104_conditional_schedules.csv').set_index(['cohort','schedule'])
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
        rng=np.random.default_rng(105100+i)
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
            conditional=adjust(score,t,flag,slope,center)
            c=ap(y,conditional)
            np.testing.assert_allclose([a,b,c],reference.loc[(name,seed),['stack','previous','full']].values,rtol=0,atol=1e-10)
            revised=revise(history,p,t,u,score,flag)
            rows.append(dict(cohort=name,schedule=seed,stack=a,exp103=b,exp104=c,full=ap(y,revised)))
            draws[name].append([boot(v,y,u,w) for v in (p,score,conditional,revised)])
        print('Verified and scored',seed,flush=True)
    d=pd.DataFrame(rows)
    tests=[]
    for i,name in enumerate(names):
        group=d[d.cohort==name]
        m=np.mean(draws[name],axis=0)
        assert np.isfinite(m).all() and len(group)==20
        for j,key in enumerate(['stack','exp103','exp104']):
            low,high=np.quantile(m[3]-m[j],[.005,.995])
            diff=group.full-group[key]
            tests.append(dict(cohort=name,engines=cohorts[i][3].shape[1],control=key,
                              control_ap=group[key].mean(),full_ap=group.full.mean(),delta=diff.mean(),
                              lower=low,upper=high,wins=int((diff>0).sum())))
    print(pd.DataFrame(tests).to_string(index=False))
    stem='exp105'
    d.to_csv(r/f'{stem}_schedules.csv',index=False)
    pd.DataFrame(tests).to_csv(r/f'{stem}_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
