"""Exploratory comparison to the original deep queue."""
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
def read(prefix):
    return pd.concat([pd.read_csv(r/f'exp118_{prefix}{b}.csv') for b in (104,103)])
keys=['batch','complete','rep','schedule']
d=read('guard_')
base=read('').query("method=='deep' and compact==0")
assert len(d)==4800 and not d.duplicated(keys+['method','compact']).any()
z=d.merge(base[keys+['coverage','reviews','useful']],on=keys,validate='many_to_one',suffixes=('','_ref'))
assert len(z)==4800 and z.lost.eq(0).all()
assert (z.coverage-z.coverage_ref==z.added).all()
assert (z.reviews<=z.reviews_ref).all()
z['visit_gain']=z.useful-z.useful_ref
z['win']=z.added>0
g=z.groupby(['method','compact','batch','complete'])[['coverage','added','win','visit_gain','reviews','beyond']].mean()
g.to_csv(r/'exp118_guard_summary.csv')
print(g.xs(0,level='compact').round(4).to_string())
