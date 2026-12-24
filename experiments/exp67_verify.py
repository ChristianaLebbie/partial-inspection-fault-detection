"""Independently reconstruct choices, net yield and simultaneous intervals."""
from exp59_fixed import (np,pd,load_ai4i,root,average_precision_score,hidden_mask,
    visible_mask,random_mix,apply_schedule,past_features,StratifiedGroupKFold)
from pfi.schedules import round_robin
from exp67_policy import prior_choice

d=load_ai4i()
base=root/'results'
y=d.y
n,ids=np.unique(d.unit,return_inverse=True)
w=np.vstack([np.ones(len(n)),np.random.default_rng(6702).multinomial(len(n),np.ones(len(n))/len(n),2000)])
cost=np.array([[0,1,2],[2,0,1],[3,1,0]])
methods=['first','log_gain','per_sensor','brier','learned','prior','hybrid']
truth=np.array([dict(A=0,B=1,C=2).get(d.meta['revealing'].get(m),3) for m in d.meta['mode']])
effects={}
tables=[]
changes=[]
def total(x):
    return w@np.bincount(ids,weights=x,minlength=len(n))
for schedule,fn in [('random',random_mix),('rotating',round_robin)]:
    for seed in range(6700,6705):
        stem=f'exp67_{schedule}_{seed}'
        if not (base/(stem+'.csv')).exists():continue
        t=pd.read_csv(base/(stem+'.csv'))
        assert t.seed.eq(seed).all() and t.schedule.eq(schedule).all()
        with np.load(base/'predictions'/(stem+'.npz')) as z:
            assert np.array_equal(z['unit'],d.unit) and np.array_equal(z['y'],y)
            assert list(z['methods'])==list(t.method)==methods
            a,i,f,p,b,h,v,use=[z[q] for q in ('actions','initial','fold','scores','alarm','hidden','visible','override')]
            cut=z['cuts'][f]
        expected=p>cut[:,:7]
        expected[:,1:] |= p[:,0:1]>cut[:,7:8]
        assert np.isfinite(p).all() and np.array_equal(expected,b)
        assert np.all(cut[:,7]>=cut[:,0])
        sch=fn(d,seed+100)
        assert np.array_equal(h,hidden_mask(d,sch)) and np.array_equal(v,visible_mask(d,sch))
        assert np.array_equal(np.array(list('ABC'))[i],sch)
        assert len(np.unique(np.c_[ids,f],axis=0))==len(n)
        assert (a[:,0]==-1).all() and np.isin(a[:,1:],[0,1,2]).all() and (a[:,1:]!=i[:,None]).all()
        x=apply_schedule(d.X,sch,d.groups)
        history=past_features(x,d.unit,d.order)
        for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,d.unit)):
            assert np.all(f[te]==k)
            train,_=next(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],d.unit[tr]))
            prior,trigger=prior_choice(x,history,d.groups,tr[train],te,i,cost)
            assert np.array_equal(prior,a[te,5]) and np.array_equal(trigger,use[te])
        assert np.array_equal(a[:,6],np.where(use,a[:,5],a[:,4]))
        assert np.array_equal(p[:,6],np.where(use,p[:,5],p[:,4]))
        changes.append([schedule,seed,len(y),use.sum(),(a[:,6]!=a[:,4]).sum(),(v&b[:,0]&~b[:,6]).sum(),(v&~b[:,0]&b[:,6]).sum()])
        rates={}
        for j in range(7):
            extra=cost[i,a[:,j]] if j else np.zeros(len(y),int)
            expected=[average_precision_score(y,p[:,j]),b[h,j].mean(),b[v,j].mean(),
                      b[y==0,j].mean()*100,b[y==1,j].mean(),extra.mean(),
                      (a[h,j]==truth[h]).mean()]
            np.testing.assert_allclose(t.iloc[j,3:10].to_numpy(float),expected,atol=1e-12,rtol=0)
            net=(b[:,j].astype(int)-b[:,0])*y
            t.loc[j,'net_tp']=net.sum()
            t.loc[j,'extra_readings']=extra.sum()
            if j:
                rates[j]=1000*total(net)/total(extra)
                assert np.isclose(rates[j][0],1000*net.sum()/extra.sum())
                t.loc[j,'yield_per_1000']=rates[j][0]
        tables.append(t)
        for j in range(1,6):
            effects.setdefault((schedule,'yield_vs_'+methods[j]),[]).append(rates[6]-rates[j])
        for name,mask,j in [('hidden_vs_learned',h,4),('visible_vs_first',v,0),('FA_per100',y==0,None)]:
            delta=b[:,6].astype(int)-(b[:,j] if j is not None else 0)
            effects.setdefault((schedule,name),[]).append(100*total(mask*delta)/total(mask))
print(len(tables),'runs verified')
df=pd.concat(tables)
means=df.groupby(['schedule','method']).mean(numeric_only=True).drop(columns='seed')
print(means[['hidden','visible','FA_per100','new_sensors','yield_per_1000']].round(4).to_string())
if len(tables)==10:
    assert len(effects)==16 and all(len(v)==5 for v in effects.values())
    arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
    assert np.isfinite(arr).all()
    se=arr[:,1:].std(axis=1,ddof=1)
    c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
    r=pd.DataFrame(list(effects),columns=['schedule','metric'])
    r['estimate']=arr[:,0]
    r['lower']=arr[:,0]-c*se
    r['upper']=arr[:,0]+c*se
    r['passed']=[hi<=1 if m=='FA_per100' else lo>0 if m.startswith('yield') else lo>=-1
                 for m,lo,hi in zip(r.metric,r.lower,r.upper)]
    print(r.round(4))
    r.to_csv(base/'exp67_paired.csv',index=False)
    means.to_csv(base/'exp67_means.csv')
    df.to_csv(base/'exp67_yields.csv',index=False)
    pd.DataFrame(changes,columns=['schedule','seed','rows','triggered','switched','lost_visible','added_visible']).to_csv(base/'exp67_switches.csv',index=False)
