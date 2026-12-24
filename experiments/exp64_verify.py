"""Recompute all primary metrics and simultaneous paired bounds from local predictions."""
from exp59_fixed import np,pd,load_ai4i,root,average_precision_score,hidden_mask,visible_mask,random_mix
from pfi.schedules import round_robin
d=load_ai4i()
base=root/'results'
y=d.y
n,ids=np.unique(d.unit,return_inverse=True)
w=np.vstack([np.ones(len(n)),np.random.default_rng(6402).multinomial(len(n),np.ones(len(n))/len(n),2000)])
cost=np.array([[0,1,2],[2,0,1],[3,1,0]])
effects={}
tables=[]
changes=[]
for schedule,fn in [('random',random_mix),('rotating',round_robin)]:
    for seed in range(6400,6410):
        stem=f'exp64_{schedule}_{seed}'
        if not (base/(stem+'.csv')).exists():continue
        t=pd.read_csv(base/(stem+'.csv'))
        assert t.seed.eq(seed).all() and t.schedule.eq(schedule).all()
        with np.load(base/'predictions'/(stem+'.npz')) as z:
            assert np.array_equal(z['unit'],d.unit) and np.array_equal(z['y'],y)
            assert list(z['methods'])==list(t.method)==['first','fixed','uniform','matched','adaptive']
            a,i,f,p,b,h,v=[z[q] for q in ('actions','initial','fold','scores','alarm','hidden','visible')]
            cut=z['cuts'][f]
            expected=p>cut[:,:5]
            expected[:,1:] |= p[:,0:1]>cut[:,5:6]
            assert np.isfinite(p).all() and np.array_equal(expected,b)
            assert np.all(cut[:,5]>=cut[:,0])
            changes.append([schedule,seed,v.sum(),(v&b[:,0]&~b[:,4]).sum(),(v&~b[:,0]&b[:,4]).sum()])
        sch=fn(d,seed+100)
        assert np.array_equal(h,hidden_mask(d,sch)) and np.array_equal(v,visible_mask(d,sch))
        assert np.array_equal(np.array(list('ABC'))[i],sch)
        assert set(f)==set(range(5)) and len(np.unique(np.c_[ids,f],axis=0))==len(n)
        assert (a[:,0]==-1).all() and np.isin(a[:,1:],[0,1,2]).all() and (a[:,1:]!=i[:,None]).all()
        for k in range(5):
            for g in range(3):
                ix=(f==k)&(i==g)
                assert np.array_equal(np.sort(a[ix,3]),np.sort(a[ix,4]))
                assert len(set(a[ix,1]))==1
        truth=np.array([dict(A=0,B=1,C=2).get(d.meta['revealing'].get(m),3) for m in d.meta['mode']])
        for j in range(5):
            expected=[average_precision_score(y,p[:,j]),b[h,j].mean(),b[v,j].mean(),
                      b[y==0,j].mean()*100,b[y==1,j].mean(),cost[i,a[:,j]].mean() if j else 0.,
                      (a[h,j]==truth[h]).mean()]
            np.testing.assert_allclose(t.iloc[j,3:].to_numpy(float),expected,atol=1e-12,rtol=0)
        tables.append(t)
        def totals(mask,val):
            return w@np.bincount(ids[mask],weights=val[mask],minlength=len(n))
        for j,mask in [(1,h),(2,h),(3,h),(0,v),(4,y==0)]:
            metric=['visible_vs_first','hidden_vs_fixed','hidden_vs_uniform','hidden_vs_matched','FA_per100'][j]
            delta=b[:,4].astype(int)-(b[:,j] if j!=4 else 0)
            rates=100*totals(mask,delta)/totals(mask,np.ones(len(y)))
            effects.setdefault((schedule,metric),[]).append(rates)
print(len(tables),'verified')
means=pd.concat(tables).groupby(['schedule','method']).mean(numeric_only=True).drop(columns='seed')
print(means.round(5).to_string())
if len(tables)==20:
    pd.DataFrame(changes,columns=['schedule','seed','visible','lost','recovered']).to_csv(base/'exp64_visible.csv',index=False)
    arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
    assert np.isfinite(arr).all()
    se=arr[:,1:].std(axis=1,ddof=1)
    c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
    r=pd.DataFrame(list(effects),columns=['schedule','metric'])
    r['estimate']=arr[:,0]
    r['lower']=arr[:,0]-c*se
    r['upper']=arr[:,0]+c*se
    r['passed']=[hi<=1 if m=='FA_per100' else lo>=-1 if m=='visible_vs_first' else lo>0
                 for m,lo,hi in zip(r.metric,r.lower,r.upper)]
    print(r.round(4))
    r.to_csv(base/'exp64_paired.csv',index=False)
    means.to_csv(base/'exp64_means.csv')
