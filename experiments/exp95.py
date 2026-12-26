"""Score frozen FD004 predictions, loading outcomes only after prediction."""
from exp93 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                   LogisticRegression,threadpool_limits,ap,boot,smooth,logit,revisit)
from exp94 import rule

def main():
    with np.load(r/'predictions/exp95_fd004.npz') as z:
        p,c,h,s,g,t,ids=[z[k] for k in 'p c h s g t ids'.split()]
    units,u=np.unique(ids,return_inverse=True)
    u=u.ravel()
    n=len(units)
    assert np.array_equal(units,np.arange(1,n+1))
    assert (np.diff(t)[np.diff(u)==0]==1).all()
    a,b=smooth(p,g,u,t)
    v,c,h,s=[logit(np.clip(q.astype(float),1e-9,1-1e-9)) for q in [p,c,h,s]]
    extra=np.column_stack([b,revisit(v,u,t,g)])
    x=np.column_stack([v,c,h,s,np.log1p(t),a,v-a,extra,extra*(v-a)[:,None]])
    train=[]
    labels=[]
    for name in ('fd001','fd002','fd003'):
        ds=load_cmapss(name.upper())
        train.append(features(name,ds,np.unique(ds.unit,return_inverse=True)[1].ravel(),0)[0])
        labels.extend(ds.y)
    scores=dict(stack=p,anchor=np.maximum(v,a))
    for key,width in [('generic',7),('full',15)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(np.vstack(train)[:,:width],labels)
        scores[key]=rule(v,a,model.decision_function(x[:,:width]),True)
        assert np.max(abs(scores[key]-scores['anchor']))<=.50000001
    final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
    assert len(final)==n
    end=np.r_[np.diff(u)!=0,True]
    y=(final[u]+t[end][u]-t<=30).astype(int)
    assert np.array_equal(y[end],final<=30)
    rng=np.random.default_rng(95001)
    w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),20000).astype(np.int32)])
    draws={key:boot(val,y,u,w) for key,val in scores.items()}
    rows=[]
    for key,val in scores.items():
        delta=draws['full']-draws[key]
        assert np.isfinite(delta).all()
        lo,hi=np.quantile(delta,[1/120,119/120])
        rows.append(dict(method=key,engines=n,cycles=len(y),positive_cycles=y.sum(),
                         positive_engines=y[end].sum(),AP=ap(y,val),terminal_AP=ap(y[end],val[end]),
                         full_minus_method=ap(y,scores['full'])-ap(y,val),lower=lo,upper=hi))
    d=pd.DataFrame(rows)
    print(d.to_string(index=False))
    d.to_csv(r/'exp95_fd004.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
