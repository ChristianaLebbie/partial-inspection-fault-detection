"""Verify coverage, protection and paired counts before reporting."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp72_counts.csv')
keys=['dataset','schedule','seed','fold']
assert len(d)==434 and (d.groupby(keys).size()==7).all()
assert not d.duplicated(keys+['method']).any()
arms=d.set_index(keys+['method'])
def arm(name):
    return arms.xs(name,level='method').sort_index()
b=arm('bounded')
r=arm('rescue')
c=arm('cheapest')
assert (d.lost==0).all() and (b.lost_cheap==0).all() and (r.lost_cheap==0).all()
for field in ['tp','fp','hidden_tp','visible_tp']:
    np.testing.assert_equal(b[field].values,c[field].values)
    assert (r[field].fillna(0)>=c[field].fillna(0)).all()
assert (c.visits-b.visits==b.certified).all()
assert (b.readings<=c.readings).all()
old=pd.read_csv(root/'exp71_counts.csv')
old.loc[old.dataset!='AI4I','dataset']+='_mean'
pd.testing.assert_frame_equal(old.set_index(keys+['method']).sort_index(),
    arms.loc[old.set_index(keys+['method']).sort_index().index,old.columns.drop(keys+['method'])],check_dtype=False)
s=d.drop(columns=['fold','cutoff','max_pair']).groupby(keys[:3]+['method']).sum(min_count=1)
s=s.groupby(level=[0,1,3]).mean()
s['yield1000']=1000*(s.tp-s.first_tp)/s.readings.replace(0,np.nan)
s['fa100']=100*s.fp/s.negative
s.to_csv(root/'exp72_summary.csv')
print(s.loc[(slice(None),slice(None),['bounded','cheapest','rescue']),['tp','fp','readings','certified','visible_tp']].to_string())

pressure=pd.read_csv(root/'exp72_pressure.csv')
assert len(pressure)==42 and not pressure.duplicated(keys+['method']).any()
p=pressure.set_index(keys+['method'])
cheap=p.xs('cheapest',level='method')
guard=p.xs('bounded',level='method')
assert (guard[['tp','fp']]==cheap[['tp','fp']]).all().all()
assert (guard.lost_cheap==0).all() and (guard.readings<=cheap.readings).all()
print('Pressure checks passed')
