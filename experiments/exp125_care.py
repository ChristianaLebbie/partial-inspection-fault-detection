"""Exploratory direct event ranking on the CARE anomaly labels."""
from exp122 import read,cluster_ap,seeds
from exp125 import np,pd,root,StandardScaler,make_pipeline,LogisticRegression,threadpool_limits

def load(farm):
    data=read(farm)
    u=np.unique([t[0] for t in data],return_inverse=True)[1].ravel()
    y=np.array([t[1] for t in data])
    def summary(v):
        a=v[:,[0,1,4,5]]
        return np.stack([a.mean(0),a.std(0),np.quantile(a,.95,axis=0)],axis=1).ravel()
    x=np.array([[summary(t[2][j]) for t in data] for j in range(len(seeds))])
    return u,y,x

def main():
    _,labels,x=load('A')
    scale=StandardScaler().fit(x.reshape(-1,12))
    z=scale.transform(x.reshape(-1,12)).reshape(x.shape)
    diffs=(z[:,labels==1,None,:]-z[:,None,labels==0,:]).reshape(-1,12)
    assert len(diffs)==363
    rank=LogisticRegression(C=.01,fit_intercept=False,max_iter=2000).fit(
        np.vstack([diffs,-diffs]),np.repeat([1,0],len(diffs)))
    blocks=[slice(0,6),slice(6,12),slice(None)]
    models=[LogisticRegression(C=.01,max_iter=2000).fit(z.reshape(-1,12)[:,s],np.tile(labels,3)) for s in blocks]
    rows=[]
    result=[]
    for farm in 'BC':
        u,y,test=load(farm)
        n=int(u.max()+1)
        w=np.random.default_rng(125000+ord(farm)).multinomial(n,np.full(n,1/n),20000)[:,u]
        ok=(w@y>0)&(w@(1-y)>0)
        weights=np.vstack([np.ones(len(y),int),w[ok]])
        delta=0
        for seed,a in zip(seeds,test):
            v=scale.transform(a)
            c,h,p=[m.predict_proba(v[:,s])[:,1] for m,s in zip(models,blocks)]
            vals=dict(rank=rank.decision_function(v),equal=(c+h)/2,point=p)
            ap={k:cluster_ap(y,t,weights) for k,t in vals.items()}
            delta+=(ap['rank']-ap['equal'])/len(seeds)
            rows.append(dict(farm=farm,seed=seed,**{k:s[0] for k,s in ap.items()}))
        lo,hi=np.percentile(delta[1:],[1.25,98.75])
        result.append(dict(farm=farm,turbines=n,events=len(y),gain=delta[0],lower=lo,upper=hi,omitted=(~ok).sum()))
    for label,table in [('care_masks',rows),('care',result)]:
        df=pd.DataFrame(table)
        df.to_csv(root/f'results/exp125_{label}.csv',index=False)
        print(df.to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
