"""Reconstruct both historical FD004 cohorts without changing fitted rules."""
from exp93 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                   LogisticRegression,threadpool_limits,ap,boot,smooth,logit,revisit)
from exp94 import rule

def fit(seed):
    train,labels=[],[]
    for name in ('fd001','fd002','fd003'):
        ds=load_cmapss(name.upper())
        train.append(features(name,ds,np.unique(ds.unit,return_inverse=True)[1].ravel(),seed)[0])
        labels.extend(ds.y)
    models=[]
    for width in [7,15]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        models.append(model.fit(np.vstack(train)[:,:width],labels))
    return models

def test_features(vals,i,u,t):
    p,c,h,s,g=[vals[k][i] for k in 'pchsg']
    a,b=smooth(p,g,u,t)
    v,c,h,s=[logit(np.clip(q.astype(float),1e-9,1-1e-9)) for q in [p,c,h,s]]
    extra=np.column_stack([b,revisit(v,u,t,g)])
    return np.column_stack([v,c,h,s,np.log1p(t),a,v-a,extra,extra*(v-a)[:,None]]),p

def audit(complete,models):
    rng=np.random.default_rng(98000+int(complete))
    if complete:
        ds=load_cmapss('FD004')
        u=np.unique(ds.unit,return_inverse=True)[1].ravel()
        y=np.asarray(ds.y,int)
        ref=pd.read_csv(r/'exp94_seeds.csv').query("dataset=='fd004'").sort_values('seed')
        name='complete'
    else:
        with np.load(r/'predictions/exp97_fd004.npz') as z:
            t,u=z['t'],z['ids']-1
            vals={k:z[k] for k in 'pchsg'}
        final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
        ref=pd.read_csv(r/'exp97_schedules.csv').sort_values('schedule')
        name='truncated'
    n=int(u.max()+1)
    assert (n,len(ref))==((249,3) if complete else (248,20))
    eligible=[np.where(u==j)[0] for j in range(n) if 0<y[u==j].sum()<(u==j).sum()]
    w=np.vstack([np.ones(n,np.int32),1-np.eye(n,dtype=np.int32),
                 rng.multinomial(n,np.full(n,1/n),10000).astype(np.int32)])
    draws=[]
    within=[]
    for i,row in enumerate(ref.itertuples()):
        if complete:
            x,controls=features('fd004',ds,u,i)
            p=controls[0]
        else:
            x,p=test_features(vals,i,u,t)
        scores=[p]
        for model in models[i if complete else 0]:
            scores.append(rule(x[:,0],x[:,5],model.decision_function(x[:,:model.n_features_in_]),True))
        np.testing.assert_allclose([ap(y,v) for v in scores],[row.stack,row.generic,row.full],rtol=0,atol=1e-10)
        within.append([[ap(y[idx],v[idx]) for idx in eligible] for v in scores])
        draws.append([boot(v,y,u,w) for v in scores])
        print(name,i+1,flush=True)
    m=np.mean(draws,axis=0)
    e=np.mean(within,axis=0)
    assert np.isfinite(m).all()
    k=len(eligible)
    b=rng.multinomial(k,np.full(k,1/k),10000)
    rows=[]
    for j,key in enumerate(['stack','generic']):
        d=m[2]-m[j]
        de=e[2]-e[j]
        for metric,count,point,sim,drop in [
            ('pooled',n,ref.full.mean()-ref[key].mean(),d[n:],d[:n]),
            ('within',k,de.mean(),b@de/k,(de.sum()-de)/(k-1))]:
            lo,hi=np.quantile(sim,[.00625,.99375])
            rows.append(dict(cohort=name,metric=metric,engines=count,control=key,delta=point,
                             lower=lo,upper=hi,drop_min=drop.min(),drop_max=drop.max(),
                             positive_drops=int((drop>0).sum())))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        models=[fit(i) for i in range(3)]
        rows=audit(True,models)+audit(False,models)
        pd.DataFrame(rows).to_csv(r/'exp98_tests.csv',index=False)
