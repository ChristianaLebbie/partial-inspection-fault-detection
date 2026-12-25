"""Verify matched experiment counts and compare seed-level effects."""
import pandas as pd
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp71_counts.csv')
keys=['dataset','schedule','seed','fold']
assert len(d)==280 and not d.duplicated(keys+['method']).any()
assert (d.groupby(keys).size()==5).all()
assert d.groupby(keys)[['faults','negative','first_tp','first_fp','visible','hidden']].nunique().max().max()==1
assert (d.lost==0).all() and (d.first_tp<=d.tp).all() and (d.first_fp<=d.fp).all()
assert (d.tp<=d.faults).all() and (d.fp<=d.negative).all()
assert (d.visits>=d.tp+d.fp-d.first_tp-d.first_fp).all()
assert (d.readings>=d.visits).all()
for sub in ['hidden','visible']:
    s=d[d.dataset=='AI4I']
    assert (s[sub+'_first']<=s[sub+'_tp']).all() and (s[sub+'_tp']<=s[sub]).all()
a=d.set_index(keys+['method'])
assert a.xs('history',level='method').visits.equals(a.xs('same_gate_cheap',level='method').visits)
z=d.groupby(keys[:3]+['method']).sum(min_count=1)
assert (z.loc['AI4I'].faults==348).all()
m=z.groupby(level=[0,1,3]).mean().drop(columns='fold')
m['yield1000']=1000*(m.tp-m.first_tp)/m.readings.replace(0,np.nan)
m['fa100']=100*m.fp/m.negative
pd.testing.assert_frame_equal(m,pd.read_csv(root/'exp71_summary.csv',index_col=[0,1,2]),check_dtype=False)
for k in ['hidden','visible']:
    z[k+'_pct']=100*z[k+'_tp']/z[k]
z['fa100']=100*z.fp/z.negative
z['yield1000']=1000*(z.tp-z.first_tp)/z.readings.replace(0,np.nan)
cols=['tp','fp','readings','hidden_pct','visible_pct','fa100','yield1000']
delta=[]
for method in ['cheapest','current','same_gate_cheap','always_route']:
    diff=z.xs('history',level='method')[cols]-z.xs(method,level='method')[cols]
    delta.append(diff.assign(reference=method))
pd.concat(delta).to_csv(root/'exp71_differences.csv')
print('Matched counts, alarm preservation, gate visit totals and summary verified.')
print(m.loc['AI4I'][['tp','fp','readings','hidden_tp','visible_tp','fa100']].round(3).to_string())
