"""Exploratory system-paired comparisons of acquisition, not detection."""
from exp59_fixed import np,pd,root,load_ai4i
d=load_ai4i()
base=root/'results'
n,ids=np.unique(d.unit,return_inverse=True)
w=np.vstack([np.ones(len(n)),np.random.default_rng(6622).multinomial(len(n),np.ones(len(n))/len(n),2000)])
truth=np.array([dict(A=0,B=1,C=2).get(d.meta['revealing'].get(m),3) for m in d.meta['mode']])
effects={}
for s in ['random','rotating']:
    for seed in range(6600,6605):
        with np.load(base/'predictions'/f'exp66_{s}_{seed}.npz') as z:
            h,a,i=z['hidden'],z['actions'],z['initial']
            assert np.array_equal(z['unit'],d.unit)
        cost=np.array([[0,1,2],[2,0,1],[3,1,0]])[i[:,None],a[:,1:]]
        hit=(a[h,1:]==truth[h,None]).astype(int)
        for j,m in enumerate(['log_gain','per_sensor','brier']):
            for label,units,val in [('fewer_readings',ids,cost[:,j]-cost[:,3]),('reveal_gain_pp',ids[h],100*(hit[:,3]-hit[:,j]))]:
                diff=(w@np.bincount(units,weights=val,minlength=len(n)))/(w@np.bincount(units,minlength=len(n)))
                effects.setdefault((s,m,label),[]).append(diff)
arr=np.array([np.mean(x,axis=0) for x in effects.values()])
assert np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['schedule','method','metric'])
r['estimate']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
r.to_csv(base/'exp66_efficiency.csv',index=False)
print(r.round(4))
