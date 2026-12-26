"""Exploratory alignment diagnostic. Scores held fixed, schedules rotated within unit."""
from exp91 import np,pd,ap,logit,r,smooth,random_mix,load_cmapss,load_scania

def main():
    base=pd.read_csv(r/'exp92_seeds.csv')
    rows=[]
    for data,d in base.groupby('dataset'):
        ds=load_scania(100_000,24) if data=='scania' else load_cmapss(data.upper())
        _,u=np.unique(ds.unit,return_inverse=True)
        u=u.ravel()
        t=np.asarray(ds.order)
        idx=np.lexsort((t,u))
        counts=np.bincount(u)
        start=np.cumsum(counts)-counts
        for row in d.itertuples():
            with np.load(r/'predictions'/f'exp57_{data}_STACK_CHS_s{row.seed}.npz') as z:
                p=z['p'].astype(float)
            c=logit(np.clip(p,1e-9,1-1e-9))
            g=np.asarray(random_mix(ds,100+row.seed))
            rng=np.random.default_rng(92900+row.seed)
            for rep in range(21):
                shift=rng.integers(counts) if rep else np.zeros_like(counts)
                j=start[u[idx]]+(np.arange(len(u))-start[u[idx]]+shift[u[idx]])%counts[u[idx]]
                assert np.array_equal(u[idx],u[idx[j]])
                fake=g.copy()
                fake[idx]=g[idx[j]]
                a,b=smooth(p,fake,u,t)
                value=ap(ds.y,np.where(c>=a,c,np.maximum(c,(a+b)/2)))
                if not rep:
                    assert abs(value-row.revised)<1e-10
                rows.append(dict(dataset=data,seed=row.seed,rotation=rep,score=value))
        m=pd.DataFrame(rows).query('dataset==@data').groupby('rotation').score.mean()
        print(data,m[0]-m.iloc[1:].mean(),int((m.iloc[1:]>=m[0]).sum()),flush=True)
    pd.DataFrame(rows).to_csv(r/'exp92_placebo.csv',index=False)

if __name__=='__main__':
    main()
