"""Post-hoc audit of all fixed decisions and the no-history ablation."""
from exp59_fixed import np,pd,root,average_precision_score
from itertools import product
base=root/'results'
effects={}
tables=[]
for schedule in ['random','rotating']:
    for seed in range(6400,6410):
        stem=f'exp64_{schedule}_{seed}'
        t=pd.read_csv(base/(stem+'_controls.csv'))
        assert t.method.tolist()==[''.join(a) for a in product('BC','AC','AB')]+['no_history']
        assert t.seed.eq(seed).all() and t.schedule.eq(schedule).all()
        with np.load(base/'predictions'/(stem+'.npz')) as z:
            protected=z['scores'][:,0]>z['cuts'][z['fold'],5]
            h,v,y,b,u,i,f=[z[q] for q in ('hidden','visible','y','alarm','unit','initial','fold')]
        with np.load(base/'predictions'/(stem+'_controls.npz')) as z:
            p,a,alarms=[z[q] for q in ('scores','actions','alarm')]
            assert np.array_equal((p>z['cuts'][f])|protected[:,None],alarms) and (a!=i[:,None]).all()
        n,ids=np.unique(u,return_inverse=True)
        if not tables:
            w=np.vstack([np.ones(len(n)),np.random.default_rng(6403).multinomial(len(n),np.ones(len(n))/len(n),2000)])
        cost=np.array([[0,1,2],[2,0,1],[3,1,0]])
        for j,m in enumerate(t.method):
            if j<8: assert np.array_equal(np.array(list('ABC'))[a[:,j]],np.array(list(m))[i])
            q=alarms[:,j]
            vals=[average_precision_score(y,p[:,j]),q[h].mean(),q[v].mean(),100*q[y==0].mean(),q[y==1].mean(),cost[i,a[:,j]].mean()]
            np.testing.assert_allclose(vals,t.iloc[j,3:9].to_numpy(float),atol=1e-12,rtol=0)
            delta=b[h,4].astype(int)-q[h]
            rates=100*(w@np.bincount(ids[h],weights=delta,minlength=len(n)))/(w@np.bincount(ids[h],minlength=len(n)))
            effects.setdefault((schedule,m),[]).append(rates)
        tables.append(t)
arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
assert np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['schedule','method'])
r['gain_pp']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
means=pd.concat(tables).groupby(['schedule','method']).mean(numeric_only=True).drop(columns='seed').reset_index()
result=means.merge(r,validate='one_to_one')
print(result[['schedule','method','hidden','new_sensors','gain_pp','lower','upper']].round(4))
result.to_csv(base/'exp64_secondary.csv',index=False)
