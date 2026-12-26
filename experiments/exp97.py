"""Paired FD004 tests, conditional on trained model and recorded schedule design."""
from exp93 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                   LogisticRegression,threadpool_limits,ap,boot,smooth,logit,revisit)
from exp94 import rule
from scipy.stats import binomtest

def main():
    train=[]
    labels=[]
    for name in ('fd001','fd002','fd003'):
        ds=load_cmapss(name.upper())
        train.append(features(name,ds,np.unique(ds.unit,return_inverse=True)[1].ravel(),0)[0])
        labels.extend(ds.y)
    models={}
    for key,width in [('generic',7),('full',15)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        models[key]=model.fit(np.vstack(train)[:,:width],labels)
    with np.load(r/'predictions/exp97_fd004.npz') as z:
        t,ids=z['t'],z['ids']
        vals={key:z[key] for key in 'pchsg'}
    units,u=np.unique(ids,return_inverse=True)
    u=u.ravel()
    n=len(units)
    assert n==248 and np.array_equal(units,np.arange(1,n+1))
    assert len(np.unique(vals['g'],axis=0))==20
    assert (np.diff(t)[np.diff(u)==0]==1).all()
    final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
    end=np.r_[np.diff(u)!=0,True]
    y=(final[u]+t[end][u]-t<=30).astype(int)
    assert y.sum()==864 and y[end].sum()==53
    rng=np.random.default_rng(97020)
    w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),5000).astype(np.int32)])
    rows=[]
    draws=[]
    for i in range(20):
        p,c,h,s,g=[vals[k][i] for k in 'pchsg']
        a,b=smooth(p,g,u,t)
        v,c,h,s=[logit(np.clip(q.astype(float),1e-9,1-1e-9)) for q in [p,c,h,s]]
        extra=np.column_stack([b,revisit(v,u,t,g)])
        x=np.column_stack([v,c,h,s,np.log1p(t),a,v-a,extra,extra*(v-a)[:,None]])
        scores=dict(stack=p)
        for key,model in models.items():
            scores[key]=rule(v,a,model.decision_function(x[:,:model.n_features_in_]),True)
        rows.append(dict(schedule=97000+i,**{k:ap(y,z) for k,z in scores.items()}))
        draws.append([boot(scores[k],y,u,w) for k in ('stack','generic','full')])
        print(i+1,flush=True)
    d=pd.DataFrame(rows)
    m=np.mean(draws,axis=0)
    assert np.isfinite(m).all()
    tests=[]
    for j,key in enumerate(['stack','generic']):
        delta=d.full-d[key]
        wins=int((delta>0).sum())
        trials=int((delta!=0).sum())
        lo,hi=np.quantile(m[2]-m[j],[.0125,.9875])
        tests.append(dict(control=key,full_ap=d.full.mean(),control_ap=d[key].mean(),
                          delta=delta.mean(),lower=lo,upper=hi,wins=wins,non_ties=trials,
                          adjusted_sign_p=min(1.,2*binomtest(wins,trials).pvalue) if trials else 1.))
    print(tests)
    d.to_csv(r/'exp97_schedules.csv',index=False)
    pd.DataFrame(tests).to_csv(r/'exp97_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
