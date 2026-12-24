"""Paired bootstrap of average precision over units. Uses saved predictions only."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
ds=sys.argv[1]
assert ds in ('ai4i','fd003','fd004')
strata=[]
if ds=='ai4i':
    sys.path.insert(0,str(root.parent/'src'))
    from pfi.data import load_ai4i
    from pfi.schedules import ai4i_realistic,hidden_mask,visible_mask
    data=load_ai4i()
n=10 if ds=='ai4i' else 3
methods=['current','fixed_history','gated_history','stack_fixed','stack_gated']
def prepare(y,p,unit):
    order=np.argsort(-p,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
    def ap(w):
        weights=w[unit[order]]
        pos=np.cumsum(weights*y[order])[ends]
        total=np.cumsum(weights)[ends]
        return np.dot(np.diff(pos,prepend=0),pos/np.maximum(total,1))/pos[-1]
    return ap
pairs=[]
summary=[]
for i in range(5900,5900+n):
    stem=f'exp59_{ds}_seed{i}'
    table=pd.read_csv(root/(stem+'.csv'))
    assert list(table.method)==methods and (table.seed==i).all() and (table.data==ds).all()
    with np.load(root/'predictions'/(stem+'.npz')) as z:
        y=z['y']
        assert list(z['methods'])==methods
        unit=np.unique(z['unit'],return_inverse=True)[1]
        assert len(np.unique(z['fold']))==5
        assert np.isfinite(z['scores']).all()
        assert all(np.unique(z['fold'][unit==k]).size==1 for k in np.unique(unit))
        if ds=='ai4i':
            assert np.array_equal(data.y,y) and np.array_equal(data.unit,z['unit'])
            sch=np.asarray(ai4i_realistic(data,100+i))
            gap=z['alarm'][:,-1].astype(int)-z['alarm'][:,-2]
            counts=[]
            for field,mask in [('hidden',hidden_mask(data,sch)),('visible',visible_mask(data,sch))]:
                assert np.all(y[mask]==1)
                assert np.allclose(z['alarm'][mask].mean(0),table[field])
                counts.append([np.bincount(unit[mask],weights=gap[mask],minlength=unit.max()+1),
                               np.bincount(unit[mask],minlength=unit.max()+1)])
            strata.append(counts)
        if i==5900:
            u0,y0=unit,y
            size=unit.max()+1
        assert np.array_equal(unit,u0) and np.array_equal(y,y0)
        f=[prepare(y,z['scores'][:,j],unit) for j in range(5)]
        assert np.allclose([fn(np.ones(size)) for fn in f],table.PR_AUC,atol=1e-10,rtol=0)
        assert np.allclose(z['alarm'][y==1].mean(0),table.recall)
        assert np.allclose(z['alarm'][y==0].mean(0)*100,table.FA_per100)
        pairs.append(f[-2:])
        summary.append(table)
avg=pd.concat(summary).groupby('method').mean(numeric_only=True).drop(columns='seed').loc[methods]
rng=np.random.default_rng(5901)
diff=[]
weights=[]
while len(diff)<1000:
    w=np.bincount(rng.integers(0,size,size),minlength=size)
    if not w[unit[y==1]].sum() or not w[unit[y==0]].sum():continue
    diff.append(np.mean([g(w)-a(w) for a,g in pairs]))
    weights.append(w)
lo,hi=np.quantile(diff,[.025,.975])
delta=avg.loc['stack_gated','PR_AUC']-avg.loc['stack_fixed','PR_AUC']
print(avg,delta,lo,hi)
avg.to_csv(root/f'exp59_{ds}_means.csv')
row=dict(dataset=ds,seeds=n,units=size,delta=delta,lower=lo,upper=hi)
if strata:
    for j,key in enumerate(['hidden','visible']):
        a=np.asarray(strata)[:,j]
        ratios=(a[:,0]@np.asarray(weights).T)/(a[:,1]@np.asarray(weights).T)
        assert np.isfinite(ratios).all()
        row[key]=avg.loc['stack_gated',key]-avg.loc['stack_fixed',key]
        row[key+'_lo'],row[key+'_hi']=np.quantile(ratios.mean(0),[.025,.975])
pd.DataFrame([row]).to_csv(root/f'exp59_{ds}_paired.csv',index=False)
