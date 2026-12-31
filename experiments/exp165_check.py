"""Verify equal budgets and paired warning accounting for Experiment 165."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a,b=[pd.read_csv(r/f'exp165_{k}.csv') for k in ('engines','forced')]
for d in (a,b):
    assert not d.duplicated(['engine','rule']).any()
    assert set(d.engine)==set(range(66,91))
    assert d.groupby('rule').size().eq(25).all()
v=a.query("rule=='maximum'").set_index('engine')
h=a.query("rule=='agreement'").set_index('engine')
assert h.visits.sum()==0 and h[['tp','fp','kept']].equals(v[['tp','fp','kept']])
assert h.positive.sum()+h.negative.sum()==1547
for _,t in b.groupby('rule'):
    t=t.set_index('engine')
    assert (t.visits==v.tp+v.fp).all()
    assert (t.tp+t.lost==v.tp).all() and (t.fp+t.cleared==v.fp).all()
    assert t.cutoff.nunique()==1
print(b.groupby('rule')[['visits','tp','fp','kept','lost','cleared']].sum())
print('engines with alarms',h[h.fp>0].fp)
