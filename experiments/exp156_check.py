"""Check paired DS02 counts, first-warning delays and reproducibility."""
from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp156_conditions.csv')
b=pd.read_csv(r/'exp155_conditions.csv')
d=pd.read_csv(r/'exp156_delays.csv')
keys=['j','dirty']
def block(x,mode,name):
    return x[(x['mode']==mode)&(x.method==name)].set_index(keys).sort_index()
base=block(b,'frozen','retain')
assert len(a)==480 and len(d)==1440
assert not d.duplicated(['method','mode','unit','j','target']).any()
cols='n positive tp fp near near_fp first first_lost lost recovered added cleared'.split()
for (mode,name),t in a.groupby(['mode','method']):
    t=t.set_index(keys).sort_index()
    assert t.index.equals(base.index)
    for k in ['n','near','positive','first']: assert (t[k]==base[k]).all()
    assert (t.tp==base.tp+t.recovered-t.lost).all()
    assert (t.fp==base.fp+t.added-t.cleared).all()
    ok=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
    assert (ok==t.passed).all()
    if mode=='global' and not name.endswith('_median'):
        pd.testing.assert_frame_equal(t[cols],block(b,'frozen',name)[cols])
    q=d[(d.method==name)&(d['mode']==mode)]
    assert len(q)==90 and q.preserved.sum()==90-t.first_lost.sum()
    if mode=='schedule' and name=='pool':
        print(q.lag.value_counts().sort_index())
        assert ok.all() and (q.lag==0).sum()==q.preserved.sum()
print('Verified 480 conditions, 1440 timing records and four Experiment 155 controls.')
