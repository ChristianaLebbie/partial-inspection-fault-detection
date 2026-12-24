"""Exploratory net additional detections per 1,000 extra sensor readings."""
from exp59_fixed import np,pd,root,load_ai4i
d=load_ai4i()
base=root/'results'
n,ids=np.unique(d.unit,return_inverse=True)
w=np.vstack([np.ones(len(n)),np.random.default_rng(6625).multinomial(len(n),np.ones(len(n))/len(n),2000)])
methods=['log_gain','per_sensor','brier','adaptive']
diffs={}
levels=[]
for s in ['random','rotating']:
    rates=[]
    for seed in range(6600,6605):
        with np.load(base/'predictions'/f'exp66_{s}_{seed}.npz') as z:
            a,i,b,y=z['actions'],z['initial'],z['alarm'],z['y']
            assert np.array_equal(z['unit'],d.unit) and np.array_equal(y,d.y)
        cost=np.array([[0,1,2],[2,0,1],[3,1,0]])[i[:,None],a[:,1:]]
        net=(b[:,1:].astype(int)-b[:,0:1])*y[:,None]
        def total(x):
            return w@np.column_stack([np.bincount(ids,weights=v,minlength=len(n)) for v in x.T])
        ratio=1000*total(net)/total(cost)
        assert np.allclose(ratio[0],1000*net.sum(0)/cost.sum(0))
        rates.append(ratio)
    values=np.mean(rates,axis=0)
    for j,m in enumerate(methods[:-1]):
        diffs[s,m]=values[:,3]-values[:,j]
        levels.append([values[0,3],values[0,j]])
arr=np.array(list(diffs.values()))
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(diffs),columns=['schedule','comparator'])
r[['adaptive','reference']]=np.asarray(levels)
r['gain']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
r.to_csv(base/'exp66_yield.csv',index=False)
print(r.round(3))
