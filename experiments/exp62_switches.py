"""Exploratory same-record analysis, designed after seeing early results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from pfi.data import load_ai4i
from pfi.schedules import random_mix,round_robin,hidden_mask,visible_mask

ds=load_ai4i()
base=root/'results'
rows=[]
for seed in range(6200,6210):
    pair=[]
    for name,schedule in [('random',random_mix),('rotating',round_robin)]:
        group=schedule(ds,seed+100)
        with np.load(base/'predictions'/f'exp62_{name}_{seed}.npz') as z:
            assert np.array_equal(ds.y,z['y']) and np.array_equal(ds.unit,z['unit'])
            h,v=hidden_mask(ds,group),visible_mask(ds,group)
            assert np.array_equal(h,z['hidden']) and np.array_equal(v,z['visible'])
            pair.append((group,h,v,z['alarm'],z['fold'],list(z['methods'])))
    (g,h,v,a,f,methods),(gg,hh,vv,b,ff,other)=pair
    assert methods==other and np.array_equal(f,ff)
    for condition,mask in [('hidden_to_visible',h&vv),('visible_to_hidden',v&hh),
                           ('unchanged_hidden_control',h&hh&(g==gg)),
                           ('unchanged_visible_control',v&vv&(g==gg)),
                           ('unchanged_healthy_control',(ds.y==0)&(g==gg))]:
        for j,m in enumerate(methods):
            before,after=a[mask,j],b[mask,j]
            rows.append([seed,condition,m,len(before),before.sum(),after.sum(),
                         (~before&after).sum(),(before&~after).sum()])
df=pd.DataFrame(rows,columns=['seed','condition','method','records','random_alarms',
    'rotating_alarms','added','removed'])
assert (df.rotating_alarms-df.random_alarms==df.added-df.removed).all()
df.to_csv(base/'exp62_switches.csv',index=False)
s=df.groupby(['condition','method']).sum(numeric_only=True).drop(columns='seed')
s['net_pp']=100*(s.added-s.removed)/s.records
print(s.loc[(slice(None),['stack','age_interaction','current','history']),['records','added','removed','net_pp']].round(2).to_string())
