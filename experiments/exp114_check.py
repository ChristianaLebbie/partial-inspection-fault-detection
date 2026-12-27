"""Verify budgets, replay earlier scores and check paired gains."""
import pandas as pd
import numpy as np
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
keys=['batch','cohort','schedule']
d=pd.concat([pd.read_csv(r/f'exp114_{b}.csv') for b in (104,103)])
assert len(d)==800 and d.groupby(keys).method.nunique().eq(4).all()
assert d.fp.eq(d.negatives//100).all() and d.alerts.eq(d.tp+d.fp).all()
assert d.reviews.eq((d.positives+d.negatives)//100).all()
assert (d.unique_hits<=d.useful).all() and (d.useful<=d.reviews).all()
assert (d.caught<=d.eligible).all() and (d.unique_hits<=d.eligible).all()
assert d.groupby(keys)[['fp','reviews','positives','eligible']].nunique().eq(1).all().all()
for method,prefix,col in [('fixed','exp113','fixed'),('learned','exp113','learned'),
                          ('proxy','exp113_proxy','learned'),('stack','exp112','stack')]:
    old=pd.concat([pd.read_csv(r/f'{prefix}_{b}.csv') for b in (104,103)])
    m=d[d.method==method].merge(old[keys+[col]],on=keys,validate='one_to_one')
    assert len(m)==200
    np.testing.assert_allclose(m.average_precision,m[col],atol=1e-10,rtol=0)
d['sensitivity']=d.tp/d.positives
d['fpr']=d.fp/d.negatives
summary=d.groupby(['batch','cohort','method']).mean(numeric_only=True).drop(columns='schedule')
summary.to_csv(r/'exp114_summary.csv')
tests=pd.read_csv(r/'exp114_tests.csv')
assert len(tests)==30 and (tests.low<=tests.high).all()
for z in tests.itertuples():
    g=summary.loc[(z.batch,z.cohort)]
    assert abs(g.loc['fixed','sensitivity']-g.loc[z.other,'sensitivity']-z.gain)<1e-10
print('Checks passed. Cutoff ties',d.cutoff_tie.sum())
print(tests[tests.cohort.str.startswith('fd003')].round(5).to_string(index=False))
print(summary.loc[103,['sensitivity','caught','reviews','useful','unique_hits']].round(4).to_string())
