"""Reconcile all baseline queues and evaluate frozen acceptance criteria."""
import pandas as pd
import numpy as np
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
def read(stem):
    return pd.concat([pd.read_csv(r/f'exp{stem}_{b}.csv') for b in [104,103]])
keys=['batch','cohort','schedule']
d=read('116')
assert len(d)==1600 and d.groupby(keys).method.nunique().eq(8).all()
assert (d.useful<=d.reviews).all() and (d.unique_hits<=d.useful).all()
assert d.groupby(keys).reviews.nunique().eq(1).all()
a=d.set_index(keys).sort_index()
def get(method):
    return a[a.method==method]
v=get('adaptive')
for name,stem,method in [('primary','115','fixed'),('stack','115','stack'),('combined','115_union','fixed_first')]:
    old=read(stem)
    if 'policy' in old:
        old=old[old.policy=='primary']
    old=old[old.method==method].set_index(keys).sort_index()
    for col in ['unique_hits','useful','reviews']:
        pd.testing.assert_series_equal(get(name)[col],old[col])
for name,t in [('adaptive',.5),('third',1/3),('two_thirds',2/3)]:
    for col in ['unique_hits','useful','pool','lost','added']:
        np.testing.assert_array_equal(get(name)[col],np.where(v.breadth>=t,get('combined')[col],get('primary')[col]))
assert get('matched').pool.eq(get('combined').pool).all()
assert v.unique_hits.eq(get('primary').unique_hits+v.added-v.lost).all()
s=d.groupby(['batch','cohort','method']).mean(numeric_only=True).drop(columns='schedule')
s.to_csv(r/'exp116_summary.csv')
out=pd.DataFrame(dict(expanded=v.breadth>=.5,coverage=v.unique_hits,useful=v.useful,lost=v.lost,
    coverage_loss=v.unique_hits<get('primary').unique_hits,visit_loss=v.useful<get('primary').useful))
for m in ['primary','stack','combined','matched','depth4','third','two_thirds']:
    out[m]=v.unique_hits-get(m).unique_hits
    out[m+'_visits']=v.useful-get(m).useful
g=out.groupby(level=[0,1]).mean()
assert len(g)==10 and out.groupby(level=[0,1]).size().eq(20).all()
g['passed']=(g.primary>=0)&(g.primary_visits>=0)&(~g.index.get_level_values(1).str.startswith('fd003')|(g['stack']>0))
g.to_csv(r/'exp116_contrasts.csv')
print(g[['expanded','coverage','useful','primary','primary_visits','stack','matched','depth4','passed']].to_string())
print(out[['lost','coverage_loss','visit_loss']].sum())
print(g[['third','two_thirds','combined_visits']].to_string())

# Post-hoc diagnostic: same gate, expand only the fixed list to 4K.
deep=get('depth4')
compare=pd.DataFrame(index=v.index)
for col in ['unique_hits','useful','lost']:
    compare[col]=np.where(v.breadth>=.5,deep[col],get('primary')[col])
    compare['adaptive_minus_'+col]=v[col]-compare[col]
z=compare.groupby(level=[0,1]).mean()
print(z.to_string())
z.to_csv(r/'exp116_depth_diagnostic.csv')
