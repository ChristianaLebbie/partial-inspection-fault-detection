"""Verify calibration and aggregate external outcomes by engine."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
root=Path(__file__).resolve().parents[1]
base=root/'results'
data=root/'data'/'exp64_external'
rows=[]
effects={}
for k in range(1,5):
    fd=f'FD00{k}'
    raw=np.loadtxt(data/f'test_{fd}.txt')
    ids=raw[:,0].astype(int)-1
    end=np.loadtxt(data/f'RUL_{fd}.txt')
    n=len(end)
    assert (end>=0).all() and np.equal(end,np.floor(end)).all()
    expected=end[ids]+np.bincount(ids)[ids]-raw[:,1]<=30
    w=np.vstack([np.ones(n),np.random.default_rng(6420+k).multinomial(n,np.ones(n)/n,2000)])
    for schedule in ['random','rotating']:
        with np.load(base/'predictions'/f'exp64_{fd}_{schedule}.npz') as z:
            y,u,p,a,i,cut,c=[z[j] for j in ['y','unit','scores','actions','first','cut','normal']]
        assert np.array_equal(u,ids+1001) and np.array_equal(y,expected)
        assert np.isfinite(p).all() and (a!=i[:,None]).all()
        for g in range(3):
            assert np.array_equal(np.sort(a[i==g,2]),np.sort(a[i==g,3]))
        np.testing.assert_allclose(cut,np.r_[np.quantile(c[:,0],.993,method='higher'),
            np.quantile(c[:,1:],.9975,axis=0,method='higher'),np.quantile(c[:,0],.996,method='higher')])
        b=p>cut[:5]
        b[:,1:] |= p[:,0:1]>cut[5]
        for j,m in enumerate(['first','fixed','uniform','matched','adaptive']):
            cost=np.array([5,4,5])[a[:,j-1]].mean() if j else 0.
            rows.append([fd,schedule,m,n,len(y),y.sum(),len(set(ids[expected])),b[expected,j].mean(),
                         100*b[~expected,j].mean(),cost])
            if j==0:continue
            mask=expected if j!=4 else ~expected
            delta=b[:,4].astype(int)-(b[:,j] if j!=4 else 0)
            rates=100*(w@np.bincount(ids[mask],weights=delta[mask],minlength=n))/(w@np.bincount(ids[mask],minlength=n))
            effects[(fd,schedule,'gain_vs_'+m if j!=4 else 'FA_per100')]=rates
df=pd.DataFrame(rows,columns=['domain','schedule','method','engines','cycles','positive_cycles','positive_engines','recall','FA_per100','added_sensors'])
arr=np.array(list(effects.values()))
assert np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
critical=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['domain','schedule','metric'])
r['estimate']=arr[:,0]
r['lower']=arr[:,0]-critical*se
r['upper']=arr[:,0]+critical*se
r['passed']=np.where(r.metric=='FA_per100',r.upper<=1,r.lower>0)
df.to_csv(base/'exp64_external_metrics.csv',index=False)
r.to_csv(base/'exp64_external_bounds.csv',index=False)
print(df.pivot(index=['domain','schedule'],columns='method',values='recall').round(4))
print(r.groupby('metric').passed.sum())
print(r[r.metric=='FA_per100'].round(3))
(base/'exp64_external_sha256.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(data.glob('*.txt'))))
