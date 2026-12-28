"""Diagnose probability gate reversals and evaluate a locked energy baseline."""
from exp123 import (np,pd,root,train,bearing,features,predict,scores,
                    average_precision_score as ap,threadpool_limits)
from exp124_fetch import cache

def target(g,b):
    f=np.stack([features(np.load(cache/f'{g}_{b}_{j}.npy',allow_pickle=False)) for j in range(25)])
    assert f.shape==(25,2,4) and np.isfinite(f).all()
    for seed in range(124000,124005):
        axis=np.random.default_rng([seed,g,b]).integers(0,2,25)
        x=f[np.arange(25),axis]
        yield seed,np.array([(b,seed,int(j>=20),int(axis[j]!=axis[j-1]),*x[j],
            *x[j-3:j].mean(0),*x[j-3:j].ravel()) for j in range(3,25)])

def diagnose(fit):
    rows=[]
    for g in (2,3):
        for b in range(1,6):
            a=bearing(g,b)
            for seed in np.unique(a[:,1]):
                x=a[a[:,1]==seed]
                y=x[:,2]
                v=scores(fit,x)
                e,l=v['equal'],v['reliability']
                p,z=predict(fit[0],x)
                q=fit[2].predict_proba(z)[:,1]
                np.testing.assert_allclose(l-e,(q-.5)*(p[:,0]-p[:,1]),atol=1e-14)
                def margin(s):
                    return s[y==1,None]-s[y==0]
                old,new=margin(e),margin(l)
                rows.append(dict(condition=g,bearing=b,mask=int(seed),equal=ap(y,e),
                    reliability=ap(y,l),lost=int(((old>0)&(new<0)).sum()),
                    gained=int(((old<0)&(new>0)).sum()),ties=int(((old==0)|(new==0)).sum()),
                    weight=q.mean(),late_shift=(l-e)[y==1].mean(),early_shift=(l-e)[y==0].mean(),
                    brier_change=np.mean((l-y)**2-(e-y)**2)))
    df=pd.DataFrame(rows)
    ref=pd.read_csv(root/'results/exp123_masks.csv')
    for key in ('condition','bearing','mask','equal','reliability'):
        np.testing.assert_allclose(df[key],ref[key],atol=1e-12,rtol=0)
    df.to_csv(root/'results/exp124_diagnostic.csv',index=False)
    print(df.groupby('condition').mean().to_string())
    print(df[['lost','gained','ties']].sum())

def evaluate(fit):
    rows=[]
    for g,n in enumerate((7,7,3),1):
        for b in range(1,n+1):
            for seed,x in target(g,b):
                y=x[:,2]
                s=scores(fit,x)
                rms=x[:,[12,16,20,4]]
                odds=np.column_stack([m.decision_function(x[:,k:k+4]) for m,k in zip(fit[0],(4,8))])
                v=dict(median=np.median(rms,axis=1),equal=s['equal'],gate=s['reliability'],
                       logit=odds.mean(1),current=rms[:,-1],mean_energy=rms.mean(1),static=s['static'])
                rows.append(dict(condition=g,bearing=b,mask=seed,**{k:ap(y,t) for k,t in v.items()}))
    df=pd.DataFrame(rows)
    units=df.drop(columns='mask').groupby(['condition','bearing']).mean()
    d=(units['median']-units.equal).to_numpy()
    assert len(d)==17
    signs=1-2*((np.arange(2**17)[:,None]>>np.arange(17))&1)
    p=np.mean((signs*d).sum(1)>=d.sum()-1e-12)
    # Exploratory paired comparisons after the locked primary analysis.
    controls=[]
    for name in ('gate','logit','static','mean_energy','current'):
        delta=(units[name]-units.equal).to_numpy()
        tests=(signs*delta).sum(1)
        controls.append(dict(method=name,gain=delta.mean(),wins=(delta>1e-12).sum(),
            losses=(delta< -1e-12).sum(),ties=(abs(delta)<=1e-12).sum(),
            p_two_sided=np.mean(abs(tests)>=abs(delta.sum())-1e-12)))
    pd.DataFrame(controls).to_csv(root/'results/exp124_controls.csv',index=False)
    by=units.groupby(level=0).mean()
    out=pd.DataFrame([dict(gain=d.mean(),wins=(d>1e-12).sum(),losses=(d< -1e-12).sum(),
        ties=(abs(d)<=1e-12).sum(),p_one_sided=p,all_positive=bool((by['median']>by.equal).all()))])
    for label,table in [('masks',df),('bearings',units.reset_index()),('summary',out)]:
        table.to_csv(root/f'results/exp124_{label}.csv',index=False)
    print(by.to_string(),units.mean(),out.to_string(),sep='\n')

if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        fit=train(np.vstack([bearing(1,b) for b in range(1,6)]))
        diagnose(fit)
        if '--diagnose-only' not in sys.argv:
            evaluate(fit)
