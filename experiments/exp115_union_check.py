"""Reconcile exploratory queues against both single-ranking policies."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
u=pd.concat([pd.read_csv(r/f'exp115_union_{i}.csv') for i in [104,103]])
d=pd.concat([pd.read_csv(r/f'exp115_{i}.csv') for i in [104,103]])
keys=['batch','cohort','schedule']
assert len(u)==400 and u.groupby(keys).method.nunique().eq(2).all()
for method in ('fixed','stack'):
    ref=d[(d.method==method)&(d.policy=='primary')]
    m=u[u.method==method+'_first'].merge(ref,on=keys,validate='one_to_one')
    assert len(m)==200 and (m.reviews_x==m.reviews_y).all()
    assert (m.unique_hits_x==m.unique_hits_y+m.added_x-m.lost_x).all()
    assert (m.unique_hits_x<=m.useful_x).all() and (m.useful_x<=m.reviews_x).all()
g=u.groupby(['batch','cohort','method']).mean(numeric_only=True).drop(columns='schedule')
g.to_csv(r/'exp115_union_summary.csv')
print(g.to_string())
