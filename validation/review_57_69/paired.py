"""Exploratory paired system bootstrap. Requires local predictions. No raw exports."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
base=here.parents[1]/'results'/'predictions'
t=pd.read_csv(here/'common_runs.csv')
effects={}
costs=np.array([[0,1,2],[2,0,1],[3,1,0]])
reference=None
for (e,s,seed),g in t.groupby(['study','schedule','seed']):
    path=base/f"exp{e}{'_base' if e==69 else ''}_{s}_{seed}.npz"
    with np.load(path) as z:
        u,y,h,v,a,i,b,p,f,c=[z[k] for k in ('unit','y','hidden','visible','actions','initial','alarm','scores','fold','cuts')]
        assert list(z['methods'][1:5])[:3]==['log_gain','per_sensor','brier']
        assert z['methods'][4] in ['adaptive','learned']
    if reference is None:
        reference=u,y
        labels,ids=np.unique(u,return_inverse=True)
        n=len(labels)
        assert n==120
        w=np.vstack([np.ones(n),np.random.default_rng(5769).multinomial(n,np.ones(n)/n,5000)])
    assert np.array_equal(u,reference[0]) and np.array_equal(y,reference[1])
    assert len(np.unique(np.c_[ids,f],axis=0))==n
    expected=p>c[f,:-1]
    expected[:,1:] |= p[:,0:1]>c[f,-1:]
    assert np.array_equal(b,expected)
    def sums(x):
        if x.ndim==1:return (w@np.bincount(ids,weights=x))[:,None]
        return w@np.column_stack([np.bincount(ids,weights=v) for v in x.T])
    hits=b[:,1:5]
    sensor=costs[i[:,None],a[:,1:5]]
    assert (sensor>0).all()
    benefit=sums((hits.astype(int)-b[:,0:1])*y[:,None])
    denominator=sums(sensor)
    values={'hidden_pp':100*sums(hits&h[:,None])/sums(h),'visible_pp':100*sums(hits&v[:,None])/sums(v)}
    for price in [0,1,5,10]:
        values['yield_'+str(price)]=1000*benefit/(denominator+price*sums(np.ones(len(y))))
    for j,m in enumerate(['log_gain','per_sensor','brier','learned']):
        row=g[g.method==m].iloc[0]
        np.testing.assert_allclose([benefit[0,j],denominator[0,j],values['yield_0'][0,j],values['hidden_pp'][0,j],values['visible_pp'][0,j]],
                                [row.net_detections,row.new_readings,row.yield_per1000,row.hidden_pct,row.visible_pct],rtol=0,atol=1e-9)
        if j==3:continue
        for name,vals in values.items():
            effects.setdefault((m,name),[]).append(vals[:,3]-vals[:,j])
assert all(len(v)==30 for v in effects.values())
a=np.array([np.mean(v,axis=0) for v in effects.values()])
assert np.isfinite(a).all()
se=a[:,1:].std(1,ddof=1)
q=np.quantile(np.max(abs(a[:,1:]-a[:,0,None])/se[:,None],axis=0),.95)
r=pd.DataFrame(list(effects),columns=['comparator','metric'])
r['estimate']=a[:,0]
r['lower']=a[:,0]-q*se
r['upper']=a[:,0]+q*se
r.to_csv(here/'paired_bounds.csv',index=False,lineterminator='\n')
print(r.round(4))
