"""Experiment 120: fixed paired test on FD002 official test engines."""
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
    # Post-hoc controls after the locked primary analysis.
    age=LogisticRegression(max_iter=1000).fit(train_x[:,:2],ds.y[idx])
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

    raw=np.loadtxt(root/'exp64_external/test_FD002.txt')
    u=raw[:,0].astype(int)-1
    final=np.loadtxt(root/'exp64_external/RUL_FD002.txt')
    y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
    n=len(final)
    assert n==259 and np.array_equal(np.unique(u),np.arange(n))
    w=np.vstack([np.ones(n,int),np.random.default_rng(120).multinomial(n,np.full(n,1/n),10000)])
    rows=[]
    boot={}
    for seed in range(120000,120005):
        with np.load(r/f'predictions/exp120_{seed}.npz') as z:
            data=dict(z)
        t=data['t']
        np.testing.assert_array_equal(raw[:,0],data['ids'])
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
        age_score=score.copy()
        ok=~flag[ii]
        age_score[ii[ok]]+=np.tanh((age.decision_function(xx[ok,:2])-xx[ok,0])/2)
        age_score[~flag]-=2
        simple=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
        simple[ii]=history.decision_function(xx)
        row=dict(seed=seed,engines=n,positive_engines=len(np.unique(u[y==1])),flags=int(flag.sum()))
        for key,pred in dict(stack=p,base=base,zero=previous,fixed=fixed,age=age_score,sequential=simple).items():
            row[key]=ap(y,pred)
            boot[key]=boot.get(key,0)+draws_ap(pred,y,u,w)/5
        rows.append(row)
        print(row,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(r/'exp120_masks.csv',index=False)
    out=[]
    for k in ('stack','base','zero','age','sequential'):
        d=boot['fixed']-boot[k]
        low,high=np.nanpercentile(d,[2.5,97.5])
        out.append(dict(control=k,reference=df[k].mean(),fixed=df.fixed.mean(),
                        gain=(df.fixed-df[k]).mean(),low=low,high=high,undefined=int(np.isnan(d).sum())))
    pd.DataFrame(out).to_csv(r/'exp120_summary.csv',index=False)

if __name__=='__main__':
    set_num_threads(2)
    with threadpool_limits(limits=1):
        main()
