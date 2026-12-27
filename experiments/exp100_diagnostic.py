"""Exploratory FD003 base replacement on identical observations."""
from exp100 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                    LogisticRegression,threadpool_limits,ap,boot,rule,test_features,panels)

def main():
    with np.load(r/'predictions/exp100_matched.npz') as z:
        t,u=z['t'],z['ids']-1
        vals={k:z[k][None,:] for k in 'pchsg'}
    with np.load(r/'predictions/exp100_transfer.npz') as z:
        ix=z['panel']==2
        np.testing.assert_array_equal(vals['g'][0],z['g'][ix])
        np.testing.assert_array_equal(t,z['t'][ix])
        np.testing.assert_array_equal(u,z['ids'][ix]-2001)
    x,p=test_features(vals,0,u,t)
    final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD003.txt')
    y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
    assert y.sum()==291 and len(np.unique(u))==100
    cache={}
    for name in panels:
        ds=load_cmapss(name.upper())
        cache[name]=(features(name,ds,np.unique(ds.unit,return_inverse=True)[1].ravel(),0)[0],ds.y)
    scores={'matched_stack':p}
    for key,held in [('fixed_correction','fd002'),('other_panel_correction','fd003')]:
        xx,yy=zip(*(cache[name] for name in panels if name!=held))
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        pred=model.fit(np.vstack(xx),np.concatenate(yy)).decision_function(x)
        scores[key]=rule(x[:,0],x[:,5],pred,True)
    w=np.vstack([np.ones(100,np.int32),np.random.default_rng(100007).multinomial(100,np.full(100,.01),10000).astype(np.int32)])
    base=boot(p,y,u,w)
    rows=[]
    for key,s in scores.items():
        diff=boot(s,y,u,w)-base
        assert np.isfinite(diff).all()
        lo,hi=np.quantile(diff,[.0125,.9875])
        rows.append(dict(method=key,AP=ap(y,s),delta_vs_matched_stack=ap(y,s)-ap(y,p),lower=lo,upper=hi))
    print(rows)
    pd.DataFrame(rows).to_csv(r/'exp100_diagnostic.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
