"""Run from repository root using the frozen Experiment 93 inputs."""
from exp93 import (np,pd,ap,r,boot,load_scania,load_cmapss,features,engines,
                   make_pipeline,StandardScaler,LogisticRegression,threadpool_limits)

def rule(current,plain,source,regular):
    if not regular:
        return plain.copy()
    anchor=np.maximum(current,plain)
    return anchor+0.5*np.tanh(source-current)

def main():
    ref=pd.read_csv(r/'exp93_seeds.csv')
    cache={}
    for data in engines+['scania']:
        ds=load_scania(100_000,24) if data=='scania' else load_cmapss(data.upper())
        u=np.unique(ds.unit,return_inverse=True)[1].ravel()
        gaps=np.diff(ds.order)[np.diff(u)==0]
        regular=data in engines  # acquisition metadata, independent of observed outcomes
        assert regular==bool(np.all(gaps==1))
        cache[data]=(np.asarray(ds.y,int),u,regular,[features(data,ds,u,s) for s in range(3)])
        del ds
    rows=[]
    tests=[]
    for data in ['fd001','scania','fd004','fd003','fd002']:
        y,u,regular,sets=cache[data]
        sources=[d for d in engines if d!=data]
        train_y=np.concatenate([cache[d][0] for d in sources])
        n=len(np.unique(u))
        draws=20000 if data=='fd004' else 4000
        rng=np.random.default_rng(94000+list(cache).index(data))
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),draws).astype(np.int32)])
        samples=[]
        for seed,(x,controls) in enumerate(sets):
            train=np.vstack([cache[d][3][seed][0] for d in sources])
            old=ref[(ref.dataset==data)&(ref.seed==seed)].iloc[0]
            c=x[:,0]
            a=controls[1]
            anchor=rule(c,a,c,regular)
            scores=dict(stack=controls[0],anchor=anchor)
            for name,width in [('generic',7),('full',x.shape[1])]:
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
                model.fit(train[:,:width],train_y)
                p=model.decision_function(x[:,:width])
                assert abs(ap(y,p)-old[name])<1e-10
                scores[name]=rule(c,a,p,regular)
                assert np.max(abs(scores[name]-anchor))<=0.50000001
            scores['exp93']=p
            metrics={key:ap(y,v) for key,v in scores.items()}
            assert abs(metrics['stack']-old['stack'])<1e-10
            if not regular:
                assert abs(metrics['full']-old.plain)<1e-10
            rows.append(dict(dataset=data,seed=seed,**metrics))
            bs={}
            for key,v in scores.items():
                bs[key]=bs['anchor'] if key in ('generic','full') and not regular else boot(v,y,u,w)
            samples.append(pd.DataFrame(bs).to_numpy())
        m=pd.DataFrame(np.mean(samples,axis=0),columns=scores.keys())
        assert np.isfinite(m.to_numpy()).all()
        d=pd.DataFrame(rows[-3:]).mean(numeric_only=True)
        pairs=[('full',key) for key in scores if key!='full']
        if data=='fd004':
            pairs.append(('exp93','stack'))
        for method,key in pairs:
            lo,hi=np.quantile(m[method]-m[key],[1/840,839/840])
            tests.append(dict(dataset=data,method=method,control=key,draws=draws,
                              delta=d[method]-d[key],lower=lo,upper=hi))
            if key=='stack':
                print(tests[-1],flush=True)
        pd.DataFrame(rows).to_csv(r/'exp94_seeds.csv',index=False)
        pd.DataFrame(tests).to_csv(r/'exp94_tests.csv',index=False)
    assert len(rows)==15 and len(tests)==21

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
