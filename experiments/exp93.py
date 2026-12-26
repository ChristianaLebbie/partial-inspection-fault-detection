"""Experiment 93. Run from repository root with Experiment 57 caches."""
from exp91 import np,pd,ap,logit,r,boot,smooth,random_mix,load_cmapss,load_scania
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

engines=['fd001','fd002','fd003','fd004']

def revisit(c,u,t,g):
    out=np.zeros((len(c),3))
    last={}
    for i in np.lexsort((t,u)):
        key=(u[i],g[i])
        prev,older=last.get(key,(None,None))
        j=older if prev is not None and t[prev]==t[i] else prev
        if j is not None:
            assert u[i]==u[j] and t[j]<t[i] and g[i]==g[j]
            out[i]=[c[i]-c[j],np.log1p(t[i]-t[j]),1.]
        last[key]=(i,j)
    return out

def features(data,ds,u,seed):
    t=np.asarray(ds.order)
    g=np.asarray(random_mix(ds,100+seed))
    def read(name):
        with np.load(r/'predictions'/f'exp57_{data}_{name}_s{seed}.npz') as z:
            return z['p'].astype(float)
    p=read('STACK_CHS')
    a,b=smooth(p,g,u,t)
    c,hist,prior,seq=[logit(np.clip(x,1e-9,1-1e-9)) for x in
                      [p,read('expert_C'),read('expert_H'),read('expert_S')]]
    generic=np.column_stack([c,hist,prior,seq,np.log1p(t),a,c-a])
    extra=np.column_stack([b,revisit(c,u,t,g)])
    full=np.column_stack([generic,extra,extra*(c-a)[:,None]])
    revised=np.where(c>=a,c,np.maximum(c,(a+b)/2))
    return full,[p,a,revised]

def main():
    np.testing.assert_allclose(revisit(np.arange(5.),[0,0,0,0,1],np.array([1,2,2,3,4]),['A']*5)[:,0],[0,1,2,1,0])
    base=pd.read_csv(r/'exp92_seeds.csv')
    rows=[]
    intervals=[]
    cache={}
    for data in engines+['scania']:
        ds=load_scania(100_000,24) if data=='scania' else load_cmapss(data.upper())
        u=np.unique(ds.unit,return_inverse=True)[1].ravel()
        cache[data]=(np.asarray(ds.y,int),u,[features(data,ds,u,s) for s in range(3)])
        del ds
    for k,(data,(y,u,sets)) in enumerate(cache.items()):
        sources=[d for d in engines if d!=data]
        train_y=np.concatenate([cache[d][0] for d in sources])
        n=len(np.unique(u))
        rng=np.random.default_rng(93000+k)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),4000).astype(np.int32)])
        draws=[]
        for seed,(x,controls) in enumerate(sets):
            train=np.vstack([cache[d][2][seed][0] for d in sources])
            scores=dict(zip(['stack','plain','revised'],controls))
            for name,width in [('generic',7),('full',x.shape[1])]:
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
                model.fit(train[:,:width],train_y)
                scores[name]=model.decision_function(x[:,:width])
            metrics={key:ap(y,v) for key,v in scores.items()}
            ref=base[(base.dataset==data)&(base.seed==seed)].iloc[0]
            for name in ['stack','plain','revised']:
                assert abs(metrics[name]-ref[name])<1e-10
            rows.append(dict(dataset=data,seed=seed,**metrics))
            draws.append([boot(v,y,u,w) for v in scores.values()])
        d=pd.DataFrame(rows[-3:]).mean(numeric_only=True)
        m=np.mean(draws,axis=0)
        assert np.isfinite(m).all()
        for j,key in enumerate(list(scores)[:-1]):
            lo,hi=np.quantile(m[4]-m[j],[.00125,.99875])
            intervals.append(dict(dataset=data,control=key,delta=d.full-d[key],lower=lo,upper=hi))
        print(data,d.to_dict(),flush=True)
    pd.DataFrame(rows).to_csv(r/'exp93_seeds.csv',index=False)
    pd.DataFrame(intervals).to_csv(r/'exp93_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
