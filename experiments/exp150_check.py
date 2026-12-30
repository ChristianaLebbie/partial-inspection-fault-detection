"""Validate count identities and compute condition and fleet results."""
from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp150_verified_cells.csv')
k=['j','panel','kind','target']
assert len(a)==15*4*4*2*4 and not a.duplicated(k+['method']).any()
assert set(a.j)==set(range(15)) and set(a.panel)=={1,2,3,4}
assert set(a.kind)==set(range(4)) and set(a.target)=={'m7','m12'}
assert (a.select_dtypes('number')>=0).all().all()
assert (a.first_lost<=a['first']).all() and (a.first_lost<=a.lost).all()
assert (a.loc[a.kind!=0,'first']==0).all()
assert (a.near_fp<=a.fp).all() and (a.near_fp<=a.near).all()
b={m:d.set_index(k).sort_index() for m,d in a.groupby('method')}
keep=b['retain']
for t in b.values():
    assert t.index.equals(keep.index)
    for col in ['n','positive','near','first']:
        assert (t[col]==keep[col]).all()
    assert (t.tp==keep.tp+t.recovered-t.lost).all()
    assert (t.fp==keep.fp+t.added-t.cleared).all()
for col in ['recovered','added']:
    assert (b['frozen'][col]==b['guard'][col]).all()
for col in ['lost','first_lost','cleared']:
    assert (b['frozen'][col]==b['confirm_only'][col]).all()
a['corrupted']=a.kind>0
counts='n fp tp positive lost first first_lost near near_fp recovered added cleared intact_lost'.split()
for filename,keys in [('conditions',['method','j','corrupted']),('fleets',['method','panel','j','corrupted'])]:
    t=a.groupby(keys)[counts].sum().reset_index()
    t['overall']=t.fp/t.n
    t['near_rate']=t.near_fp/t.near
    t['far_rate']=(t.fp-t.near_fp)/(t.n-t.near)
    rates=['overall','near_rate','far_rate']
    assert np.isfinite(t[rates]).all().all()
    t['pass_both']=t[rates].le(.01).all(axis=1)
    t.to_csv(r/f'exp150_{filename}.csv',index=False)
    for key,d in t.groupby(['method'] if filename=='conditions' else ['method','panel']):
        if filename=='fleets' and key[0]!='frozen': continue
        print(key, d[rates].le(.01).sum().tolist(),int(d.pass_both.sum()),(100*d[rates].max()).round(4).tolist(),d[counts].sum().tolist())

