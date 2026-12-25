"""Post-hoc first-alert protection with a fixed second-score floor."""
import numpy as np
import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'results'
pred=base/'predictions'
rows=[]
effects={}
for k in range(5):
    ds=f'FD00{k}' if k else 'AI4I'
    for s in ['random','rotating']:
        for seed in ([6410] if k else range(6700,6705)):
            with np.load(pred/f'exp68_decisions_{ds}_{s}_{seed}.npz') as z:
                first,use=z['first'],z['trigger']
            if k:
                with np.load(pred/f'exp68_{ds}_{s}.npz') as z:
                    y,u,actions=z['y'],z['unit'],z['actions']
                    p=z['scores'][:,1:]
                    cuts=z['cuts'][1:3]
                    assert np.array_equal(first,z['scores'][:,0]>z['cuts'][0])
                price=np.array([5,4,5])[actions]
            else:
                with np.load(pred/f'exp67_{s}_{seed}.npz') as z:
                    y,u,h,v=z['y'],z['unit'],z['hidden'],z['visible']
                    actions=z['actions'][:,4:6]
                    p=z['scores'][:,4:6]
                    cuts=z['cuts'][z['fold'],4:6]
                    assert np.array_equal(first,z['alarm'][:,0])
                    price=np.array([[0,1,2],[2,0,1],[3,1,0]])[z['initial'][:,None],actions]
            n,ids=np.unique(u,return_inverse=True)
            w=np.vstack([np.ones(len(n)),np.random.default_rng(6810+k).multinomial(len(n),np.ones(len(n))/len(n),2000)])
            def total(x):
                return w@np.bincount(ids,weights=x,minlength=len(n))
            new=(p>cuts)&(p>=.90)&~first[:,None]
            rates=[]
            for m,j in [('learned',np.zeros(len(y),int)),('prior',np.ones(len(y),int)),('persistent',use.astype(int))]:
                idx=(np.arange(len(y)),j)
                alarm=first|new[idx]
                assert not (first&~alarm).any()
                cost=price[idx]*(~first)
                net=new[idx]& (y==1)
                rates.append(1000*total(net)/total(cost))
                rows.append([ds,s,seed,m,net.sum(),cost.sum(),rates[-1][0],100*alarm[y==0].mean(),
                             alarm[y==1].mean(),alarm[h].mean() if not k else None,
                             alarm[v].mean() if not k else None, (first&~alarm).sum()])
            for metric,vals in [('FA_per100',100*total(alarm&(y==0))/total(y==0)),
                                ('yield_vs_learned',rates[2]-rates[0]),('yield_vs_prior',rates[2]-rates[1])]:
                effects.setdefault((ds,s,metric),[]).append(vals)
arr=np.array([np.mean(vals,axis=0) for vals in effects.values()])
assert len(arr)==30 and np.isfinite(arr).all()
se=arr[:,1:].std(axis=1,ddof=1)
c=np.quantile(np.max(abs(arr[:,1:]-arr[:,0,None])/np.maximum(se[:,None],1e-12),axis=0),.95)
r=pd.DataFrame(list(effects),columns=['domain','schedule','metric'])
r['estimate']=arr[:,0]
r['lower']=arr[:,0]-c*se
r['upper']=arr[:,0]+c*se
r['passed']=np.where(r.metric=='FA_per100',r.upper<=1,r.lower>0)
r.to_csv(base/'exp68_supplement_bounds.csv',index=False)
df=pd.DataFrame(rows,columns=['domain','schedule','seed','method','added_tp','readings','yield_per_1000','FA_per100','recall','hidden','visible','lost_first'])
df.to_csv(base/'exp68_supplement.csv',index=False)
print(df[df.method=='persistent'].groupby(['domain','schedule']).mean(numeric_only=True).round(3).to_string())
print(r[r.metric=='FA_per100'].round(4))
print(r.groupby('metric').passed.sum())
