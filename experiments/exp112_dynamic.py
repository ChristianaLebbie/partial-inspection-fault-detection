"""Source-only local accuracy selection and normalized binary product ranking."""
from exp105 import np, pd, r, load_cmapss, names, ap, threadpool_limits
from scipy.spatial import cKDTree
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

def run():
    source=load_cmapss('FD002')
    x=np.column_stack([np.load(r/f'predictions/exp57_fd002_expert_{k}_s0.npz')['p'] for k in 'CHS'])
    assert x.shape==(len(source.y),3) and np.isfinite(x).all()
    tree=cKDTree(x)
    correct=(x>=.5)==np.asarray(source.y)[:,None]
    lr=LogisticRegression(max_iter=1000).fit(x,source.y)
    rows=[]
    for batch in (104,103):
        for seed in range(batch*1000,batch*1000+20):
            with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
                v=np.column_stack([z[k] for k in 'chs'])
                panel,ids,t,p=[z[k] for k in ('panel','ids','t','p')]
            _,nn=tree.query(v,k=7)
            best=correct[nn].sum(axis=1).argmax(axis=1)
            scores=dict(ola=v[np.arange(len(v)),best],linear=lr.decision_function(v),
                        logpool=logit(np.clip(v,1e-12,1-1e-12)).sum(axis=1),stack=p)
            for i,name in enumerate(names):
                mask=panel==i
                u=ids[mask].astype(int)-1000*i-1
                end=0 if i<3 else np.loadtxt(r.parent/f'data/exp64_external/RUL_{name[:5].upper()}.txt')[u]
                y=(np.bincount(u)[u]-t[mask]+end<=30).astype(int)
                rows.append(dict(cohort=name,schedule=seed,**{k:ap(y,a[mask]) for k,a in scores.items()}))
        print(batch,flush=True)
    pd.DataFrame(rows).to_csv(r/'exp112_dynamic.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
