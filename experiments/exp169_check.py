"""Independent accounting and subset check for the six-score diagnostic."""
from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp169_engines.csv')
v=pd.read_csv(r/'exp165_engines.csv').query("rule=='maximum'").set_index('engine')
assert len(a)==325 and not a.duplicated(['score','policy','engine']).any()
for _,b in a.groupby(['score','policy']):
    b=b.set_index('engine')
    assert (b.fp+b.cleared==v.fp).all() and (b.tp+b.lost==v.tp).all()
    assert (b.kept==b.delay.eq(0)).all() and (b.detected==b.tp.gt(0)).all()
    assert (b.negatives==v.negative).all() and b.positives.sum()==775
    assert b.cutoff.nunique()<=1
d=pd.read_csv(r/'exp169_dominance.csv')
assert d.shape==(27,27) and not d.duplicated(['engine','cycle']).any()
events=pd.read_csv(r/'exp166_events.csv').query('rul>30')
assert set(zip(events.unit,events.cycle))==set(zip(d.engine,d.cycle))
m=d.iloc[:,2:].values.astype(bool)
h=pd.read_csv(r/'exp169_limits.csv').iloc[0]
assert m.any(axis=1).sum()==h.required_fp==22
def mincost(k):
    return min(m[:,list(j)].any(axis=1).sum() for j in combinations(range(25),k))
assert h.upper_bound==2 and mincost(2)<=7<mincost(3)
print('minimum for two and three',mincost(2),mincost(3))
rows=[]
for unit in range(66,91):
    q=m[d.engine!=unit][:,np.arange(66,91)!=unit]
    rows.append((unit, q.any(axis=1).sum(), int(v.negative.sum()-v.loc[unit,'negative'])//100))
b=pd.DataFrame(rows,columns=['omitted','minimum_fp_keep_remaining','budget'])
print(b.nsmallest(3,'minimum_fp_keep_remaining'))
b.to_csv(r/'exp169_sensitivity.csv',index=False)
