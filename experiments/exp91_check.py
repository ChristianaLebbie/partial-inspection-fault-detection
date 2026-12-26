"""Secondary SCANIA precision check and independent implementation tests."""
from exp91 import np,pd,r,boot,smooth,ap,logit,load_scania,random_mix

def check():
    u=np.array([1,0,0,0,0,0,0,1,0])
    t=np.array([1,3,1,2,3,4,5,2,6])
    g=np.array([1,2,1,2,3,3,2,1,1])
    p=np.arange(1,10)/10
    for filtered,scores in enumerate(smooth(p,g,u,t)):
        for i in range(len(t)):
            past=sorted(np.where((u==u[i])&(t<t[i]))[0],key=lambda j:(t[j],j),reverse=True)
            seen={g[i]}
            weights={i:1}
            for lag,j in enumerate(past[:4],1):
                if not filtered or g[j] not in seen:
                    weights[j]=.7**lag
                seen.add(g[j])
            assert np.isclose(scores[i],np.average(logit(p[list(weights)]),weights=list(weights.values())))
    w=np.array([[1,1],[2,1],[1,0],[0,1]])
    y=np.arange(len(t))%2
    np.testing.assert_allclose(boot(t,y,u,w),[ap(y,t,sample_weight=row[u]) for row in w[1:]])
    d=pd.read_csv(r/'exp91_summary.csv')
    assert d.folds.sum()==125 and len(d)==6
    np.testing.assert_allclose(d.SELECT-d.STACK_CHS,d.switch+d.interaction,atol=1e-12)

def repeat():
    ds=load_scania(100_000,24)
    ids,u=np.unique(ds.unit,return_inverse=True)
    u=u.ravel()
    n=len(ids)
    y=np.asarray(ds.y,int)
    rng=np.random.default_rng(91091)
    w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),10000).astype(np.int32)])
    draws=[]
    d=pd.read_csv(r/'exp91_seeds.csv').query("dataset=='scania'").sort_values('seed')
    for seed in range(3):
        with np.load(r/'predictions'/f'exp57_scania_STACK_CHS_s{seed}.npz') as z:
            p=z['p'].astype(float)
        a,b=smooth(p,np.asarray(random_mix(ds,100+seed)),u,np.asarray(ds.order))
        scores=[b,p,a]
        names=['candidate','STACK_CHS','plain']
        np.testing.assert_allclose([ap(y,s) for s in scores],d[names].iloc[seed])
        draws.append([boot(s,y,u,w) for s in scores])
        print(seed,flush=True)
    m=np.mean(draws,axis=0)
    assert np.isfinite(m).all()
    rows=[]
    for i,j in [(0,1),(0,2),(2,1)]:
        lo,hi=np.quantile(m[i]-m[j],[.0025,.9975])
        rows.append(dict(method=names[i],reference=names[j],delta=(d[names[i]]-d[names[j]]).mean(),low995=lo,high995=hi))
    pd.DataFrame(rows).to_csv(r/'exp91_precision.csv',index=False)

if __name__=='__main__':
    check()
    repeat()
