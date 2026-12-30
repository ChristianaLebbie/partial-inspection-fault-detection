"""Reconcile 161 with the frozen 160 reference cells."""
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
a,b=[pd.read_csv(r/f'exp{i}_cells.csv') for i in (161,160)]
keys=['split','method','panel','j','corrupted']
assert len(a)==11*8*120 and not a.duplicated(keys).any()
x,y=a.set_index(keys),b.set_index(keys)
ix=x.index.intersection(y.index)
assert len(ix)==11*3*120
pd.testing.assert_frame_equal(x.loc[ix,y.columns],y.loc[ix])
assert ((100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)).equals(a.passed)
for _,z in a.groupby(['split','panel','j','corrupted']):
    t=z.set_index('method')
    base=t.loc['tilt950']
    u=t.loc[['extra25','extra50','extra75','extra90','both50']]
    assert (base.first_lost-u.first_lost==u.new_first).all()
    assert (u.tp>=base.tp).all() and (u.fp>=base.fp).all()
    assert ((u.tp+u.fp-base.tp-base.fp)<=u.queries).all()
    assert (u.iloc[:4].tp+u.iloc[:4].fp).is_monotonic_decreasing
print(a[a.split=='holdout'].groupby('method')[['queries','new_first','fp']].sum())
print(a[a.split!='holdout'].groupby('method').passed.sum())
