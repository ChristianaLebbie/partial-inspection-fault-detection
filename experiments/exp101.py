"""One frozen FD002 correction across five evaluation cohorts."""
from exp98 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                   LogisticRegression,threadpool_limits,ap,boot,rule,test_features)

names=['fd001','fd003','phm08','fd001_test','fd003_test']

def fit():
    ds=load_cmapss('FD002')
    u=np.unique(ds.unit,return_inverse=True)[1].ravel()
    train=features('fd002',ds,u,0)[0]
    lo,hi=np.quantile(train,[.005,.995],axis=0)
    train=np.clip(train,lo,hi)
    models={}
    for key,width in [('generic',7),('full',15)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        models[key]=model.fit(train[:,:width],ds.y)
    return models,lo,hi

def main():
    models,lo,hi=fit()
    with np.load(r/'predictions/exp101_transfer.npz') as z:
        data=dict(z)
    rows=[]
    tests=[]
    for i,name in enumerate(names):
        ix=data['panel']==i
        t=data['t'][ix]
        ids,u=np.unique(data['ids'][ix],return_inverse=True)
        u=u.ravel()
        n=len(ids)
        assert np.array_equal(ids-i*1000,np.arange(n)+1)
        assert (np.diff(t)[np.diff(u)==0]==1).all()
        vals={key:data[key][ix][None,:] for key in 'pchsg'}
        x,p=test_features(vals,0,u,t)
        clipped=np.clip(x,lo,hi)
        scores=dict(stack=p,anchor=np.maximum(x[:,0],x[:,5]))
        for key,model in models.items():
            z=model.decision_function(clipped[:,:model.n_features_in_])
            scores[key]=rule(x[:,0],x[:,5],z,True)
            assert np.max(abs(scores[key]-scores['anchor']))<=.50000001
        last=np.r_[np.diff(u)!=0,True]
        final=np.zeros(n) if i<3 else np.loadtxt(r.parent/f'data/exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+t[last][u]-t<=30).astype(int)
        metric={k:ap(y,v) for k,v in scores.items()}
        rows.append(dict(cohort=name,engines=n,positive_engines=y[last].sum(),cycles=len(y),
                         positive_cycles=y.sum(),feature_clip_fraction=np.mean(x!=clipped),**metric))
        rng=np.random.default_rng(101000+i)
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),10000).astype(np.int32)])
        full=boot(scores['full'],y,u,w)
        tail=.025/(3 if i<3 else 2)
        for key in ['stack','generic']:
            delta=full-boot(scores[key],y,u,w)
            assert np.isfinite(delta).all()
            lower,upper=np.quantile(delta,[tail,1-tail])
            tests.append(dict(cohort=name,control=key,delta=metric['full']-metric[key],
                              lower=lower,upper=upper))
        print(name,metric,tests[-2],flush=True)
    pd.DataFrame(rows).to_csv(r/'exp101_scores.csv',index=False)
    pd.DataFrame(tests).to_csv(r/'exp101_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
