"""Reconcile flight totals and independently check the pair/triple bound."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a,b=[pd.read_csv(r/f'exp{k}_engines.csv') for k in (170,169)]
keys=['score','policy','engine']
assert len(a)==525 and not a.duplicated(keys).any()
pd.testing.assert_frame_equal(a.set_index(keys).loc[b.set_index(keys).index],b.set_index(keys))
v=a.query("score=='reference'").set_index('engine')
s=pd.read_csv(r/'exp170_summary.csv').set_index(keys[:2])
for k,z in a.groupby(keys[:2]):
    t=z.set_index('engine')
    assert (t.fp+t.cleared==v.fp).all() and (t.tp+t.lost==v.tp).all()
    assert (t.kept==t.delay.eq(0)).all() and (t.detected==t.tp.gt(0)).all()
    assert t.negatives.sum()==772 and t.positives.sum()==775
    q=s.loc[k]
    assert np.isclose(q.accuracy,(t.tp.sum()+772-t.fp.sum())/1547)
    assert q.pass_both==((t.kept.sum()==25) and (t.fp.sum()<=7))
d=pd.read_csv(r/'exp170_dominance.csv')
old=pd.read_csv(r/'exp169_dominance.csv')
assert (d.iloc[:,:2]==old.iloc[:,:2]).all().all()
m=d.iloc[:,2:].to_numpy(bool)
assert (m<=old.iloc[:,2:].to_numpy(bool)).all()
def cost(k):
    return min(m[:,list(j)].any(axis=1).sum() for j in combinations(range(25),k))
assert cost(2)<=7<cost(3)
assert m.any(axis=1).sum()==21
print(cost(2),cost(3),d.iloc[:,2:].sum().nlargest(3))
print(a.query("score=='matched' and policy=='budget' and (fp>0 or detected==0)")[['engine','fp','kept','tp']])
