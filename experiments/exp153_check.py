from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
k=['j','panel','corrupted']
a=pd.read_csv(r/'exp153_fleets.csv')
b=pd.read_csv(r/'exp150_fleets.csv').query("method=='retain'").set_index(k).sort_index()
c=pd.read_csv(r/'exp153_matching.csv').set_index(k).sort_index()
assert len(a)==2400 and len(c)==120 and (c.choices>=1).all()
for (mode,name),g in a.groupby(['mode','method']):
    t=g.set_index(k).sort_index()
    assert t.index.equals(b.index)
    for col in ['n','near','first','positive']: assert (t[col]==b[col]).all()
    assert (t.tp==b.tp+t.recovered-t.lost).all()
    assert (t.fp==b.fp+t.added-t.cleared).all()
    ok=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
    assert (ok==t.passed).all()
    if mode=='matched':
        assert ok.all() and (t.fp==c.matched_fp).all()
    if mode=='buffer6' and name=='balanced': assert ok.all()
pairs=pd.read_csv(r/'exp153_paired.csv')
assert len(pairs)==12
for x in pairs.itertuples():
    col='first_lost' if x.endpoint=='first' else 'lost'
    totals=a[a['mode']==x.mode].groupby('method')[col].sum()
    assert totals[x.control]-totals.balanced==x.net==x.saved-x.harmed
print('Verified 2400 condition rows, exact matches in 120 cells and all 12 paired contrasts.')
print(a[a.method=='balanced'].groupby('mode')[['passed','overall','near_rate','far_rate']].agg({'passed':'sum','overall':'max','near_rate':'max','far_rate':'max'}))
