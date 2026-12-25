"""Machine-paired inference. AI4I reuses Experiment 67 calibrated decisions."""
from exp59_fixed import np,pd,root,load_ai4i,random_mix,apply_schedule,StratifiedGroupKFold,hidden_mask,visible_mask
from pfi.schedules import round_robin
from exp68_policy import history_arrays,choose
base=root/'results'
pred=base/'predictions'
d=load_ai4i()
cost=np.array([[0,1,2],[2,0,1],[3,1,0]])
rows=[]
switch=[]
effects={}
extra={}
old=pd.read_csv(base/'exp64_external_metrics.csv')
for k in range(5):
    ds=f'FD00{k}' if k else 'AI4I'
    for s,fn in [('random',random_mix),('rotating',round_robin)]:
        for seed in (range(6700,6705) if not k else [6410]):
            if not k:
                with np.load(pred/f'exp67_{s}_{seed}.npz') as z:
                    y,u,p,a,f,i,b,h,v,c=[z[t] for t in ['y','unit','scores','actions','fold','initial','alarm','hidden','visible','cuts']]
                assert np.array_equal(d.unit,u) and np.array_equal(d.y,y)
                expected=p>c[f,:7]
                expected[:,1:] |= p[:,0:1]>c[f,7:8]
                assert np.array_equal(expected,b)
                sch=fn(d,seed+100)
                assert np.array_equal(np.array(list('ABC'))[i],sch)
                assert np.array_equal(h,hidden_mask(d,sch)) and np.array_equal(v,visible_mask(d,sch))
                x=apply_schedule(d.X,sch,d.groups)
                arrays=history_arrays(x,u,d.order)
                use=np.zeros(len(y),bool)
                for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,u)):
                    assert (f[te]==fold).all()
                    fit,_=next(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr]))
                    prior,use[te]=choose(x,d.groups,arrays,tr[fit],te,i)
                    assert np.array_equal(prior,a[te,5])
                first=b[:,0]
                flags={'learned':b[:,4],'prior':b[:,5],'single':b[:,6]}
                actions={'learned':a[:,4],'prior':a[:,5],'single':a[:,6]}
            else:
                with np.load(pred/f'exp68_{ds}_{s}.npz') as z:
                    y,u,p,a,i,c,use=[z[t] for t in ['y','unit','scores','actions','first','cuts','use']]
                first=p[:,0]>c[0]
                b=(p[:,1:]>c[1:3])|(p[:,0:1]>c[3])
                flags={'learned':b[:,0],'prior':b[:,1]}
                actions={'learned':a[:,0],'prior':a[:,1]}
                row=old.query("domain==@ds and schedule==@s and method=='adaptive'").iloc[0]
                np.testing.assert_allclose([row.recall,row.FA_per100],[b[y==1,0].mean(),100*b[y==0,0].mean()],atol=1e-12)
            for group in [flags,actions]:
                group['persistent']=np.where(use,group['prior'],group['learned'])
            flags['retain']=first|flags['persistent']
            actions['retain']=actions['persistent']
            assert not (first&~flags['retain']).any()
            np.savez_compressed(pred/f'exp68_decisions_{ds}_{s}_{seed}.npz',first=first,trigger=use,alarm=flags['persistent'],action=actions['persistent'])
            n,ids=np.unique(u,return_inverse=True)
            w=np.vstack([np.ones(len(n)),np.random.default_rng(6800+k).multinomial(len(n),np.ones(len(n))/len(n),2000)])
            def total(val):
                return w@np.bincount(ids,weights=val,minlength=len(n))
            def record(metric,rate,table=effects):
                table.setdefault((ds,s,metric),[]).append(rate)
            rates={}
            for m,flag in flags.items():
                assert (actions[m]!=i).all()
                price=cost[i,actions[m]] if not k else np.array([5,4,5])[actions[m]]
                net=y*(flag.astype(int)-first)
                rates[m]=1000*total(net)/total(price)
                rows.append([ds,s,seed,m,len(y),use.sum(),(actions['persistent']!=actions['learned']).sum(),
                    net.sum(),price.sum(),1000*net.sum()/price.sum(),flag[y==1].mean(),100*flag[y==0].mean(),
                    flag[h].mean() if not k else None,flag[v].mean() if not k else None,
                    (first&~flag&(y==1)).sum(),(first&~flag&v).sum() if not k else None])
                if m in ['learned','prior']:
                    for trigger in [False,True]:
                        mask=use==trigger
                        switch.append([ds,s,seed,trigger,m,mask.sum(),net[mask].sum(),price[mask].sum()])
                if m in ['retain','persistent']:
                    record('FA_per100',100*total(flag&(y==0))/total(y==0),extra if m=='retain' else effects)
            for m in ['learned','prior']:
                record('yield_vs_'+m,rates['persistent']-rates[m])
            if not k:
                for metric,mask,ref in [('visible_vs_first',v,first),('hidden_vs_learned',h,flags['learned'])]:
                    record(metric,100*total(mask*(flags['persistent'].astype(int)-ref))/total(mask))

def bounds(table,name):
    arr=np.asarray([np.mean(t,axis=0) for t in table.values()])
    assert np.isfinite(arr).all()
    se=arr[:,1:].std(axis=1,ddof=1)
    crit=np.quantile((abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12)).max(axis=0),.95)
    t=pd.DataFrame(list(table),columns=['domain','schedule','metric'])
    t['estimate']=arr[:,0]
    t['lower']=arr[:,0]-crit*se
    t['upper']=arr[:,0]+crit*se
    t['passed']=[hi<=1 if m=='FA_per100' else lo>0 if m.startswith('yield') else lo>=-1 for m,lo,hi in zip(t.metric,t.lower,t.upper)]
    t.to_csv(base/f'exp68_{name}.csv',index=False)
    print(t.groupby('metric').passed.agg(['sum','count']))
assert len(effects)==34 and len(extra)==10
bounds(effects,'paired')
bounds(extra,'retention_bounds')
df=pd.DataFrame(rows,columns=['domain','schedule','seed','method','rows','triggered','changed_action','net_tp','readings','yield_per_1000','recall','FA_per100','hidden','visible','lost_tp','lost_visible'])
df.to_csv(base/'exp68_metrics.csv',index=False)
avg=df.groupby(['domain','schedule','method']).mean(numeric_only=True).drop(columns='seed')
avg.to_csv(base/'exp68_means.csv')
print(avg.yield_per_1000.unstack().round(3))
by=pd.DataFrame(switch,columns=['domain','schedule','seed','trigger','method','rows','net_tp','readings'])
by=by.groupby(['domain','schedule','trigger','method']).sum().drop(columns='seed')
by['yield_per_1000']=1000*by.net_tp/by.readings
by.to_csv(base/'exp68_by_trigger.csv')
