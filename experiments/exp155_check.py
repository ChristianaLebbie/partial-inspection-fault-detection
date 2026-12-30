"""Validate paired replays, exact counts and Engine 14."""
from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp155_conditions.csv')
b=pd.read_csv(r/'exp155_cells.csv')
old=pd.read_csv(r/'exp154_cells.csv')
idx=['unit','target'] if 'target' in b.columns else ['unit','kind','j','dirty']
cols='n positive tp fp near near_fp first first_lost lost recovered added cleared stable_count'.split()
for m in ['retain','guard']:
    def data(x):
        return x[(x.method==m)&(x['mode']=='frozen')].set_index(idx).sort_index()[cols]
    pd.testing.assert_frame_equal(data(old),data(b))
k=['j','dirty']
assert len(a)==720 and not a.duplicated(k+['mode','method']).any()
ref=a[a.method=='retain'].set_index(k).sort_index()
match=pd.read_csv(r/'exp155_matching.csv').set_index(k).sort_index()
for (mode,name),t in a.groupby(['mode','method']):
    t=t.set_index(k).sort_index()
    assert t.index.equals(ref.index)
    for f in ['positive','first','n','near']: assert (t[f]==ref[f]).all()
    assert (t.tp==ref.tp+t.recovered-t.lost).all()
    assert (t.fp==ref.fp+t.added-t.cleared).all()
    assert (t.first_lost<=t.lost).all() and (t.first_lost<=t['first']).all()
    ok=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
    assert (ok==t.passed).all()
    if mode=='matched': assert ok.all() and (t.fp==match.matched_fp).all()
    if name=='adaptive': assert ok.all()
t=b[(b.method=='adaptive')&(b['mode']=='frozen')]
assert t[t.unit==14].fp.sum()==0
print(t.groupby('unit')[cols].sum().to_string())
print(t.groupby('kind')[['lost','tp','fp','positive']].sum())
print('Verified all 720 condition rows and both baseline replays.')
