"""Source-only reliability routing. Run after exp123_fetch.py."""
from exp123_fetch import cache, root, np
from itertools import product
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

def features(x):
    x=x-x.mean(axis=0)
    v=np.mean(x*x,axis=0)
    return np.log(np.column_stack([np.sqrt(v),np.mean(abs(x),axis=0),
        np.max(abs(x),axis=0),np.mean(x**4,axis=0)/v**2])+1e-10)

def bearing(g,b):
    f=np.stack([features(np.load(cache/f'{g}_{b}_{j}.npy',allow_pickle=False)) for j in range(25)])
    assert np.isfinite(f).all()
    parts=[]
    for seed in range(123000,123005):
        axis=np.random.default_rng([seed,g,b]).integers(0,2,25)
        x=f[np.arange(25),axis]
        for j in range(3,25):
            parts.append((b,seed,int(j>=20),int(axis[j]!=axis[j-1]),*x[j],*x[j-3:j].mean(0),*x[j-3:j].ravel()))
    return np.array(parts)

def model(x,y):
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(x,y)

def experts(a):
    return [model(a[:,k:k+4],a[:,2]) for k in (4,8)]

def predict(fit,a):
    c,h=[m.predict_proba(a[:,k:k+4])[:,1] for m,k in zip(fit,(4,8))]
    past=fit[0].predict_proba(a[:,12:].reshape(-1,4))[:,1].reshape(-1,3)
    meta=np.column_stack([abs(c-.5),abs(h-.5),c-h,abs(c-h),past.std(1),
                          abs(c-past.mean(1)),a[:,3]])
    return np.column_stack([c,h]),meta

def train(a):
    probs=np.empty((len(a),2))
    z=np.empty((len(a),7))
    for b in range(1,6):
        mask=a[:,0]==b
        probs[mask],z[mask]=predict(experts(a[~mask]),a[mask])
    err=(probs-a[:,2,None])**2
    ok=err[:,0]!=err[:,1]
    prefer=(err[ok,0]<err[ok,1]).astype(int)
    return experts(a),model(probs,a[:,2]),model(z[ok],prefer),prefer.mean(),model(z[ok,:2],prefer)

def scores(fit,a):
    base,stack,gate,prior,reduced=fit
    p,z=predict(base,a)
    q=gate.predict_proba(z)[:,1]
    qc=reduced.predict_proba(z[:,:2])[:,1]
    c,h=p.T
    return dict(confidence=qc*c+(1-qc)*h,reliability=q*c+(1-q)*h,sequential=stack.predict_proba(p)[:,1],
        equal=(c+h)/2,static=prior*c+(1-prior)*h,current=c,hard=np.where(q>=.5,c,h))

def compare(df):
    out=[]
    signs=np.array(list(product([-1,1],repeat=5)))
    for g,m in df.groupby('condition'):
        v=m.groupby('bearing').mean()
        assert len(v)==5
        for k in ('sequential','equal','static','current','hard','confidence'):
            d=(v.reliability-v[k]).to_numpy()
            p=np.mean((signs*d).sum(1)>=d.sum()-1e-12)
            out.append(dict(condition=g,control=k,ap=v.reliability.mean(),reference=v[k].mean(),
                gain=d.mean(),wins=(d>1e-12).sum(),p_one_sided=p))
    return pd.DataFrame(out)

def main():
    fit=train(np.vstack([bearing(1,b) for b in range(1,6)]))
    rows=[]
    for g,b in product((2,3),range(1,6)):
        a=bearing(g,b)
        s=scores(fit,a)
        for seed in np.unique(a[:,1]):
            ix=a[:,1]==seed
            assert ix.sum()==22 and a[ix,2].sum()==5
            rows.append(dict(condition=g,bearing=b,mask=int(seed),
                **{k:average_precision_score(a[ix,2],v[ix]) for k,v in s.items()}))
    df=pd.DataFrame(rows)
    summary=compare(df)
    df.to_csv(root/'results/exp123_masks.csv',index=False)
    summary.to_csv(root/'results/exp123_summary.csv',index=False)
    print(summary.to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
