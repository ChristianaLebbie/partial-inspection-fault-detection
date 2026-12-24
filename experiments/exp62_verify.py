"""Verify saved fold outputs and compute paired development estimates."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

base=Path(__file__).resolve().parents[1]/'results'
runs=[]
changes=[]
effects={}
reference=None
for schedule in ['random','rotating']:
    for seed in range(6200,6210):
        stem=f'exp62_{schedule}_{seed}'
        path=base/(stem+'.csv')
        if not path.exists():continue
        table=pd.read_csv(path)
        assert len(table)==10 and table.method.is_unique
        assert table.seed.eq(seed).all() and table.schedule.eq(schedule).all()
        with np.load(base/'predictions'/(stem+'.npz')) as z:
            y,u,fold,p,f,h,v,cuts,age=[z[key] for key in
                ('y','unit','fold','scores','alarm','hidden','visible','cuts','ages')]
            assert list(z['methods'])==list(table.method)
        if reference is None:
            reference=(y,u)
            n=len(np.unique(u))
            rng=np.random.default_rng(6202)
            w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=2000)])
        assert np.array_equal(reference[0],y) and np.array_equal(reference[1],u)
        ids=np.unique(u,return_inverse=True)[1]
        assert set(fold)==set(range(5)) and len(np.unique(np.c_[ids,fold],axis=0))==n
        assert np.isfinite(p).all() and np.array_equal(f,p>cuts[fold])
        assert not (h&v).any() and (y[h|v]==1).all()
        for j,row in table.iterrows():
            expected=[average_precision_score(y,p[:,j]),f[h,j].mean(),f[v,j].mean(),
                      100*f[y==0,j].mean(),f[y==1,j].mean()]
            np.testing.assert_allclose(row.iloc[3:].to_numpy(float),expected,rtol=0,atol=1e-12)
        runs.append(table)
        def alarm(m):
            return f[:,list(table.method).index(m)].astype(int)
        candidate=alarm('age_interaction')
        def totals(mask,values):
            return w@np.bincount(ids[mask],weights=values[mask],minlength=n)
        for metric,mask,diff in [
                ('hidden_vs_stack',h,candidate-alarm('stack')),
                ('hidden_vs_fixed_history',h,candidate-alarm('fixed_history')),
                ('hidden_vs_fixed_stack',h,candidate-alarm('fixed_stack')),
                ('visible_vs_current',v,candidate-alarm('current')),
                ('FA_per100',y==0,candidate)]:
            rates=100*totals(mask,diff)/totals(mask,np.ones(len(y)))
            effects.setdefault((schedule,metric),[]).append(rates)
        stale=age[:,:5].max(1)
        bands=np.select([age[:,5:].any(1),stale<=np.log1p(1),stale<=np.log1p(3)],
                        ['unseen','one','two_three'],default='four_plus')
        for label,mask in [('hidden',h),('visible',v),('healthy',y==0),('other',(y==1)&~(h|v))]:
            for band in np.unique(bands):
                ix=mask&(bands==band)
                delta=candidate-alarm('stack')
                changes.append([schedule,seed,label,band,ix.sum(),(delta[ix]>0).sum(),(delta[ix]<0).sum()])
print(len(runs),'verified runs')
means=pd.concat(runs).groupby(['schedule','method']).mean(numeric_only=True).drop(columns='seed')
print(means.round(5))
if len(runs)==20:
    arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
    assert np.isfinite(arr).all()
    se=arr[:,1:].std(axis=1,ddof=1)
    critical=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
    result=pd.DataFrame(list(effects),columns=['schedule','metric'])
    result['estimate']=arr[:,0]
    result['lower']=arr[:,0]-critical*se
    result['upper']=arr[:,0]+critical*se
    print(result.round(4))
    result.to_csv(base/'exp62_paired.csv',index=False)
    means.to_csv(base/'exp62_means.csv')
    pd.DataFrame(changes,columns=['schedule','seed','type','age','records','added_alarms','removed_alarms']).to_csv(base/'exp62_changes.csv',index=False)
