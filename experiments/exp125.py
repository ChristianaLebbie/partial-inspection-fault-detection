"""Source-only direct ranking on matched partial vibration histories."""
from exp123 import np,pd,features,root,StandardScaler,LogisticRegression,threadpool_limits
from sklearn.metrics import average_precision_score as ap
from sklearn.pipeline import make_pipeline
from exp123_fetch import cache as source
from exp124_fetch import cache as external

def spectrum(x):
    n=len(x)
    a=np.fft.rfft(x-x.mean(0),axis=0)[1:]/n
    power=2*abs(a)**2
    power[-1]/=2
    bands=power.reshape(8,-1,2).sum(axis=1).T
    np.testing.assert_allclose(bands.sum(1),x.var(0),rtol=1e-8)
    return np.column_stack([features(x),np.log(np.sqrt(bands)+1e-10)])

def design(panel,g,b):
    folder=source if panel==123 else external
    f=np.stack([spectrum(np.load(folder/f'{g}_{b}_{j}.npy',allow_pickle=False)) for j in range(25)])
    batches=[]
    for seed in range(panel*1000,panel*1000+5):
        axis=np.random.default_rng([seed,g,b]).integers(0,2,25)
        x=f[np.arange(25),axis]
        batches.append(np.column_stack([x[3:],(x[:-3]+x[1:-2]+x[2:-1])/3]))
    return np.stack(batches)

y=np.r_[np.zeros(17,int),np.ones(5,int)]
def fit(a,key,c):
    cols=np.r_[0:4,12:16] if key in ('time_rank','equal') else np.arange(24)
    x=a[...,cols].reshape(-1,22,len(cols))
    flat=x.reshape(-1,len(cols))
    if key in ('equal','expanded_equal','point'):
        blocks=np.split(np.arange(len(cols)),1 if key=='point' else 2)
        models=[make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000)).fit(
            flat[:,k],np.tile(y,len(x))) for k in blocks]
        def score(v):
            z=v[...,cols].reshape(-1,len(cols))
            return np.mean([m.predict_proba(z[:,k])[:,1] for m,k in zip(models,blocks)],axis=0).reshape(-1,22)
        return score
    scaler=StandardScaler().fit(flat)
    z=scaler.transform(flat).reshape(x.shape)
    d=(z[:,17:,None,:]-z[:,None,:17,:]).reshape(-1,len(cols))
    assert len(d)==85*len(x)
    lr=LogisticRegression(C=c,max_iter=2000,fit_intercept=False).fit(
        np.vstack([d,-d]),np.repeat([1,0],len(d)))
    def score(v):
        return lr.decision_function(scaler.transform(v[...,cols].reshape(-1,len(cols)))).reshape(-1,22)
    return score

def main():
    out=root/'results'
    train=np.stack([design(123,1,b) for b in range(1,6)])
    models={'equal':fit(train,'equal',1.),'expanded_equal':fit(train,'expanded_equal',1.)}
    cv=[]
    for method in ('rank','point','time_rank'):
        best=-1
        for c in (.0001,.001,.01,.1,1.):
            vals=[]
            for i in range(5):
                fn=fit(np.delete(train,i,axis=0),method,c)
                vals.extend(ap(y,p) for p in fn(train[i]))
            avg=np.mean(vals)
            cv.append(dict(method=method,C=c,source_ap=avg))
            if avg>best:
                best=avg
                models[method]=fit(train,method,c)
    pd.DataFrame(cv).to_csv(out/'exp125_source.csv',index=False)
    rows=[]
    for panel,groups in [(124,{1:7,2:7,3:3}),(123,{2:5,3:5})]:
        ref=pd.read_csv(out/f'exp{panel}_masks.csv').set_index(['condition','bearing','mask'])
        for g,n in groups.items():
            for b in range(1,n+1):
                v=design(panel,g,b)
                preds={k:fn(v) for k,fn in models.items()}
                for j in range(5):
                    seed=panel*1000+j
                    row={k:ap(y,p[j]) for k,p in preds.items()}
                    np.testing.assert_allclose(row['equal'],ref.loc[(g,b,seed),'equal'],rtol=0,atol=1e-12)
                    rows.append(dict(panel=panel,condition=g,bearing=b,mask=seed,**row))
    df=pd.DataFrame(rows)
    df.to_csv(out/'exp125_masks.csv',index=False)
    units=df.drop(columns='mask').groupby(['panel','condition','bearing']).mean()
    units.to_csv(out/'exp125_bearings.csv')
    print(units.groupby(level=[0,1]).mean().to_string())
    tests=[]
    for panel in (124,123):
        u=units.loc[panel]
        signs=1-2*((np.arange(2**len(u))[:,None]>>np.arange(len(u)))&1)
        for k in ('equal','expanded_equal','point','time_rank'):
            d=(u['rank']-u[k]).to_numpy()
            tests.append(dict(panel=panel,control=k,rank_ap=u['rank'].mean(),reference=u[k].mean(),
                gain=d.mean(),wins=(d>1e-12).sum(),losses=(d< -1e-12).sum(),ties=(abs(d)<=1e-12).sum(),
                p_one_sided=np.mean((signs*d).sum(1)>=d.sum()-1e-12)))
    tab=pd.DataFrame(tests)
    print(tab.to_string(index=False))
    tab.to_csv(out/'exp125_summary.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
