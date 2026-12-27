"""Validate queue budgets and reconcile all prior comparison cells."""
import numpy as np
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
def read(i):
    return pd.concat([pd.read_csv(r/f'exp{i}_{b}.csv') for b in (104,103)])
d=read(115)
keys=['batch','cohort','schedule','method']
assert len(d)==3200 and d.groupby(keys).policy.nunique().eq(4).all()
prior=read(114)[keys+['reviews','useful','unique_hits']]
m=d.merge(prior,on=keys,validate='many_to_one',suffixes=('','_old'))
assert len(m)==3200 and (m.reviews==m.reviews_old).all()
o=m[m.policy=='original']
assert (o.useful==o.useful_old).all() and (o.swaps==0).all()
assert (m.unique_hits==m.unique_hits_old+m.added-m.lost).all()
assert (m.unique_hits<=m.represented).all() and (m.useful<=m.reviews).all()
assert (m.unique_hits<=m.useful).all() and (m.lost<=m.swaps).all()
pivot=d.pivot(index=keys,columns='policy',values='represented')
assert (np.diff(pivot[['original','conservative','primary','unrestricted']],axis=1)>=0).all()
s=d.groupby(['batch','cohort','method','policy']).mean(numeric_only=True).drop(columns='schedule')
s.to_csv(r/'exp115_summary.csv')
a=d.pivot(index=keys[:3],columns=['method','policy'],values='unique_hits')
z=a['fixed','primary']
out=pd.DataFrame(dict(fixed=z,old=a['fixed','original'],stack=a['stack','primary'],
                      learned=a['learned','primary'],proxy=a['proxy','primary'],
                      gain=z-a['fixed','original'],margin=z-a['stack','primary']))
out['loss_vs_old']=out.gain<0
out['win_vs_stack']=out.margin>0
g=out.groupby(level=[0,1]).mean()
g.to_csv(r/'exp115_contrasts.csv')
print(g.to_string())
print(s.xs(('fixed','primary'),level=('method','policy')).to_string())
