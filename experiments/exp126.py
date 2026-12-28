"""Experiment 126. Age-aware averaging under intermittent history delay."""
from exp123 import experts, bearing, np, pd, root, threadpool_limits
from exp124 import target
from sklearn.metrics import average_precision_score
out=root/'results'
rates=(.1,.25,.5)
lags=(0,1,3,6,9)

def aps(s,y):
    # Evaluate each schedule realization separately, including exact ties.
    order=np.argsort(-s,axis=1)
    values=np.take_along_axis(s,order,axis=1)
    hits=y[order].cumsum(1)
    result=(hits*y[order]/np.arange(1,len(y)+1)).sum(1)/y.sum()
    for i in np.flatnonzero((np.diff(values,axis=1)==0).any(1)):
        result[i]=average_precision_score(y,s[i])
    return result

def replay(c,h,uniform,rate,lag):
    t=np.arange(len(c))
    age=np.where((uniform<rate)&(t>=lag),lag,0)
    cached=h[t-age]
    w=.5*np.exp2(-age/3)
    return age,dict(equal=(c+cached)/2,decay=(1-w)*c+w*cached,
                    discard=np.where(age==0,(c+cached)/2,c))

def flip(d):
    sums=np.array([0.])
    for v in d:
        sums=np.r_[sums,sums+v]
    return np.mean(sums<=5e-13)

def holm(p):
    ix=np.argsort(p)
    adjusted=np.empty(len(p))
    adjusted[ix]=np.minimum(1,np.maximum.accumulate(np.array(p)[ix]*np.arange(len(p),0,-1)))
    return adjusted

def main():
    fit=experts(np.vstack([bearing(1,b) for b in range(1,6)]))
    rows=[]
    for panel,groups in [(124,{1:7,2:7,3:3}),(123,{2:5,3:5})]:
        ref=pd.read_csv(out/f'exp{panel}_masks.csv').set_index(['condition','bearing','mask'])
        for g,count in groups.items():
            for b in range(1,count+1):
                if panel==124:
                    batches=target(g,b)
                else:
                    x=bearing(g,b)
                    batches=[(int(s),x[x[:,1]==s]) for s in np.unique(x[:,1])]
                for seed,a in batches:
                    y=a[:,2]
                    c,h=[m.predict_proba(a[:,k:k+4])[:,1] for m,k in zip(fit,(4,8))]
                    fresh=average_precision_score(y,(c+h)/2)
                    current=average_precision_score(y,c)
                    np.testing.assert_allclose(fresh,ref.loc[(g,b,seed),'equal'],rtol=0,atol=1e-12)
                    u=np.random.default_rng([126,panel,g,b,seed]).random((20,len(y)))
                    for rate in rates:
                        for lag in lags:
                            age,preds=replay(c,h,u,rate,lag)
                            measures={k:aps(s,y).mean() for k,s in preds.items()}
                            rows.append(dict(panel=panel,condition=g,bearing=b,mask=seed,
                                rate=rate,lag=lag,stale=(age>0).mean(),current=current,fresh=fresh,**measures))
    df=pd.DataFrame(rows)
    units=df.drop(columns='mask').groupby(['panel','rate','lag','condition','bearing']).mean().reset_index()
    summaries=[]
    for (panel,rate,lag),v in units.groupby(['panel','rate','lag']):
        d=(v.decay-v.equal).to_numpy()
        summaries.append(dict(panel=panel,rate=rate,lag=lag,n=len(d),
            **v[['stale','current','fresh','equal','decay','discard']].mean().to_dict(),
            gain=d.mean(),wins=(d>1e-12).sum(),losses=(d< -1e-12).sum(),
            p=flip(d),min_condition_gain=(v.decay-v.equal).groupby(v.condition).mean().min()))
    s=pd.DataFrame(summaries)
    s['holm']=1.
    for panel in (123,124):
        ix=(s.panel==panel)&(s.lag>0)
        s.loc[ix,'holm']=holm(s.loc[ix,'p'])
    for key,frame in [('masks',df),('bearings',units),('summary',s)]:
        frame.to_csv(out/f'exp126_{key}.csv',index=False)
    print(s[s.rate==.5].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
