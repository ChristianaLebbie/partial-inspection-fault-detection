"""Paired test of asymmetric updates on frozen equipment predictions."""
from exp91 import np,pd,ap,logit,r,boot,smooth,random_mix,load_cmapss,load_scania

def main():
    old=pd.read_csv(r/'exp91_seeds.csv')
    rows=[]
    tests=[]
    for k,data in enumerate(['fd001','fd002','fd003','fd004','scania']):
        ds=load_scania(100_000,24) if data=='scania' else load_cmapss(data.upper())
        ids,u=np.unique(ds.unit,return_inverse=True)
        u=u.ravel()
        y=np.asarray(ds.y,int)
        n=len(ids)
        rng=np.random.default_rng(92000+k)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),2000).astype(np.int32)])
        draws=[]
        for seed in range(3):
            with np.load(r/'predictions'/f'exp57_{data}_STACK_CHS_s{seed}.npz') as z:
                p=z['p'].astype(float)
            a,b=smooth(p,np.asarray(random_mix(ds,100+seed)),u,np.asarray(ds.order))
            current=logit(np.clip(p,1e-9,1-1e-9))
            fast=np.maximum(current,a)
            revised=np.where(current>=a,current,np.maximum(current,(a+b)/2))
            scores=dict(stack=p,plain=a,fast=fast,revised=revised)
            metrics={key:ap(y,v) for key,v in scores.items()}
            ref=old[(old.dataset==data)&(old.seed==seed)].iloc[0]
            np.testing.assert_allclose([metrics['stack'],metrics['plain'],ap(y,b)],[ref.STACK_CHS,ref.plain,ref.candidate])
            rows.append(dict(dataset=data,seed=seed,**metrics))
            draws.append([boot(v,y,u,w) for v in scores.values()])
        d=pd.DataFrame(rows[-3:]).mean(numeric_only=True)
        m=np.mean(draws,axis=0)
        assert np.isfinite(m).all()
        for j,key in enumerate(['stack','plain','fast']):
            lo,hi=np.quantile(m[3]-m[j],[1/600,599/600])
            tests.append(dict(dataset=data,control=key,delta=d.revised-d[key],lower=lo,upper=hi))
        print(data,d.to_dict(),flush=True)
    pd.DataFrame(rows).to_csv(r/'exp92_seeds.csv',index=False)
    pd.DataFrame(tests).to_csv(r/'exp92_tests.csv',index=False)

if __name__=='__main__':
    main()
