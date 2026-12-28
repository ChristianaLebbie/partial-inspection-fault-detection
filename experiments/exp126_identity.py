"""Post-hoc identity-error stress test. Conditional on fixed source donors."""
from exp126 import (experts,bearing,np,pd,threadpool_limits,target,aps,flip,holm,out)

def combine(c,received,asset,origin,available):
    mismatch=(asset!=origin)&available
    return np.where(mismatch,c,(c+received)/2)

def main():
    source=np.vstack([bearing(1,b) for b in range(1,6)])
    current,history=experts(source)
    bank=history.predict_proba(source[:,8:12])[:,1]
    rows=[]
    for panel,groups in [(124,{1:7,2:7,3:3}),(123,{2:5,3:5})]:
        for g,count in groups.items():
            for b in range(1,count+1):
                if panel==124:
                    batches=target(g,b)
                else:
                    x=bearing(g,b)
                    batches=[(int(s),x[x[:,1]==s]) for s in np.unique(x[:,1])]
                asset=panel*1000+g*10+b
                for seed,a in batches:
                    y=a[:,2]
                    c=current.predict_proba(a[:,4:8])[:,1]
                    h=history.predict_proba(a[:,8:12])[:,1]
                    rng=np.random.default_rng([126,2,panel,g,b,seed])
                    draws=rng.random((100,len(a)))
                    donor=rng.integers(len(bank),size=draws.shape)
                    available=rng.random(draws.shape)<.8
                    for rate in (.01,.05,.1,.25):
                        bad=draws<rate
                        received=np.where(bad,bank[donor],h)
                        origin=np.where(bad,source[donor,0],asset)
                        guarded=combine(c,received,asset,origin,True)
                        partial=combine(c,received,asset,origin,available)
                        assert np.array_equal(guarded,np.where(bad,c,(c+h)/2))
                        pred=dict(equal=(c+received)/2,guarded=guarded,partial=partial,
                                  current=c[None,:],clean=((c+h)/2)[None,:])
                        rows.append(dict(panel=panel,condition=g,bearing=b,mask=seed,rate=rate,
                            actual=bad.mean(),**{k:aps(v,y).mean() for k,v in pred.items()}))
    df=pd.DataFrame(rows)
    units=df.drop(columns='mask').groupby(['panel','rate','condition','bearing']).mean().reset_index()
    table=[]
    for (panel,rate),v in units.groupby(['panel','rate']):
        d=v.guarded-v.equal
        table.append(dict(panel=panel,rate=rate,**v[['actual','equal','guarded','partial','current','clean']].mean().to_dict(),
            gain=d.mean(),wins=(d>1e-12).sum(),losses=(d< -1e-12).sum(),
            min_condition=d.groupby(v.condition).mean().min(),p=flip(d.to_numpy()),
            p_current=flip((v.guarded-v.current).to_numpy())))
    s=pd.DataFrame(table)
    s['holm']=holm(s.p)
    s['holm_current']=holm(s.p_current)
    for name,frame in [('masks',df),('bearings',units),('summary',s)]:
        frame.to_csv(out/f'exp126_identity_{name}.csv',index=False)
    print(s.to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
