"""Frozen agreement rules. See validation/exp139_protocol.md."""
from exp138 import np,pd,r,files,beta
import sys

def policies(x,threshold):
    # Deduplicate peer-only diagnostics by visit. These scores must be
    # identical across all perturbations before computing causal lags.
    keys=np.column_stack([x[:,0],x[:,1]]).astype(int)
    visits,ix,inv=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    inv=inv.ravel()
    for j in (5,11):
        assert np.allclose(x[ix,j][inv],x[:,j],rtol=0,atol=1e-10)
    keep=x[:,4]>0
    flag=x[:,6]>threshold
    rules={'retain':keep,'guard_exclude':keep|(flag&(x[:,5]>0)),
           'guard_replace':keep|(flag&(x[:,11]>0))}
    u,t=visits.T
    both=(x[ix,5]>0)&(x[ix,11]>0)
    agree=both.copy()
    for lag in range(4):
        valid=(np.arange(len(u))>=lag)&(u==np.roll(u,lag))&(t-np.roll(t,lag)<=12)
        agree &= valid&np.roll(both,lag)
        rules['agreement'+str(lag+1)]=keep|(flag&agree[inv])
    return rules

def evaluate(paths):
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    rows=[]
    for cohort,path in zip(['complete','prefix','new_schedule'],paths):
        chunks=[]
        for f in files(path):
            seed,target=f.stem.split('_')
            x=np.load(f)
            rules=policies(x,lim.loc[int(seed),target])
            chunks.append(pd.DataFrame(dict(engine=x[:,0],y=x[:,2]>0,kind=x[:,3],**rules)))
        data=pd.concat(chunks,ignore_index=True)
        rng=np.random.default_rng(139)
        for cond,m in [('unaltered',data.kind==0),('corrupted',data.kind!=0)]:
            pos=m&data.y
            neg=m&~data.y
            pick=data[neg].groupby('engine').sample(n=1,random_state=rng).index
            for name in rules:
                out=data[name]
                k=out.loc[pick].sum()
                n=len(pick)
                new=out&~data.retain
                assert (data.retain<=out).all()
                rows.append([cohort,cond,name,pos.sum(),neg.sum(),(out&pos).sum(),(out&neg).sum(),
                    (new&pos).sum(),(new&neg).sum(),(data.retain&pos&~out).sum(),
                    data.engine[new&pos].nunique(),n,k,beta.ppf(.95,k+1,n-k) if k<n else 1])
    t=pd.DataFrame(rows,columns='cohort condition method positives negatives tp fp recovered added lost engines_helped engines probe_fp upper95'.split())
    print(t.query("method in ['retain','agreement3']").to_string(index=False))
    t.to_csv(r/'exp139_results.csv',index=False)
if __name__=='__main__':
    assert len(sys.argv)==4
    evaluate(sys.argv[1:])

