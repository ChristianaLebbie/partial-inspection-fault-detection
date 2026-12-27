"""Validate matched comparisons and the disjoint-group objective on small examples."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
def load(i):
    return pd.concat([pd.read_csv(r/f'exp{i}_{b}.csv') for b in (104,103)])
rng=np.random.default_rng(118)
for trial in range(100):
    u=rng.integers(0,4,size=8)
    s=rng.normal(size=8)
    f=np.argsort(-s)
    a=s.copy()
    a[f[np.unique(u[f],return_index=True)[1]]]+=2
    def objective(ix):
        return s[ix].sum()+2*len(np.unique(u[ix]))
    for k in (1,3,5):
        np.testing.assert_allclose(objective(np.argsort(-a)[:k]),
                                   max(objective(list(v)) for v in combinations(range(8),k)))
keys=['batch','complete','rep','schedule']
d=load(118)
assert len(d)==14400 and not d.duplicated(keys+['method','compact']).any()
assert d.groupby(keys).size().eq(12).all()
assert (d.useful<=d.reviews).all() and (d.coverage<=d.eligible).all()
assert (d.coverage<=d.useful).all() and d.groupby(keys).budget.nunique().eq(1).all()
assert d[d.compact==0].eval('reviews==budget').all()
assert d[d.compact==1].eval('coverage==useful and reviews<=100').all()
old=load(117).query("method=='deep'").set_index(keys).sort_index()
ref=d.query("method=='deep' and compact==0").set_index(keys).sort_index()
for col in ('coverage','useful','reviews','eligible'):
    pd.testing.assert_series_equal(old[col],ref[col])
assert ref.beyond.eq(0).all()
out=[]
for (name,c),part in d.groupby(['method','compact']):
    g=part.set_index(keys).sort_index()
    assert (g.coverage-ref.coverage==g.added-g.lost).all()
    diff=g.coverage-ref.coverage
    h=g.assign(gain=diff,visit_gain=g.useful-ref.useful,saved=ref.reviews-g.reviews,
               wins=diff>0,losses=diff<0,miss=g.lost>0)
    out.append(h.reset_index())
z=pd.concat(out).groupby(['method','compact','batch','complete']).mean(numeric_only=True)
z.to_csv(r/'exp118_summary.csv')
print(z.loc['bonus2'][['coverage','gain','visit_gain','saved','wins','losses','miss','beyond']].round(3).to_string())
print(z.groupby(level=[0,1])[['gain','visit_gain','saved','miss']].mean().round(3).to_string())
