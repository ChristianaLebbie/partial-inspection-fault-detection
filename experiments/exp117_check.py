"""Check matched candidate pools and summarize paired differences."""
import numpy as np
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
d=pd.concat([pd.read_csv(r/f'exp117_{b}.csv') for b in (104,103)])
keys=['batch','complete','rep','schedule']
assert len(d)==6000 and d.groupby(keys).method.nunique().eq(5).all()
assert d.groupby(keys)[['reviews','eligible','breadth']].nunique().eq(1).all().all()
assert (d.coverage<=d.eligible).all() and (d.useful<=d.reviews).all()
assert (d.coverage<=d.useful).all()
for name,g in d.groupby('method'):
    factor={'deep':4,'shallow':2}.get(name,np.where(g.breadth>=50,4,2))
    assert (g.pool==factor*g.reviews).all()
a=d.set_index(keys).sort_index()
def get(m):
    return a[a.method==m]
v=get('adaptive')
assert len(v)==1200
delta=pd.DataFrame(index=v.index)
delta['expanded']=v.breadth>=50
for c in ('coverage','useful'):
    np.testing.assert_array_equal(v[c],np.where(delta.expanded,get('deep')[c],get('shallow')[c]))
    for m in ('stack','combined','shallow','deep'):
        delta[m+'_'+c]=v[c]-get(m)[c]
g=delta.groupby(level=[0,1]).mean()
assert len(g)==6 and delta.groupby(level=[0,1]).size().eq(200).all()
g['dominates']=g.drop(columns='expanded').ge(0).all(axis=1)
g.to_csv(r/'exp117_contrasts.csv')
s=d.groupby(['batch','complete','method'])[['reviews','pool','eligible','coverage','useful']].mean()
s.to_csv(r/'exp117_summary.csv')
print(g.to_string())
print(s.xs('adaptive',level='method').to_string())

# Exploratory randomized gate expectation conditional on each fleet's expansion count.
for col in ('coverage','useful'):
    frequency=delta.expanded.groupby(level=[0,1,2]).transform('mean')
    delta['random_'+col]=v[col]-(frequency*get('deep')[col]+(1-frequency)*get('shallow')[col])
assert v.useful.eq(v.reviews).all()
assert v.groupby(level=[0,1,2]).reviews.nunique().eq(1).all()
random=delta[['random_coverage','random_useful']].groupby(level=[0,1]).mean()
random.to_csv(r/'exp117_random.csv')
print(random)
