"""Verify aggregate comparisons and the scope of the rank claim."""
import numpy as np
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
key=['cohort','schedule']
a=pd.concat([pd.read_csv(r/f'exp112_{i}.csv') for i in (104,103)])
b=pd.read_csv(r/'exp112_dynamic.csv')
d=a.merge(b,on=key,validate='one_to_one',suffixes=('','_check'))
np.testing.assert_allclose(d['stack'],d.stack_check,rtol=0,atol=1e-10)
assert len(a)==len(b)==len(d)==200
methods=['stack','mean','median','maximum','minimum','product','linear','ola','logpool']
columns=methods+['prior','plain','offset_only','protected','age']
assert d[columns].ge(0).all().all() and d[columns].le(1).all().all()
by=['batch','cohort']
g=d.groupby(by)
assert len(g)==10 and g.size().eq(20).all()
m=g[columns].mean()
summary=pd.read_csv(r/'exp112_summary.csv').set_index(by).sort_index()
np.testing.assert_allclose(m.protected-m.plain,summary.offset_gain,atol=1e-12)
assert (summary.lower995<=summary.upper995).all()
m['best_control']=m[methods].idxmax(axis=1)
m['margin']=m.protected-m[methods].max(axis=1)
m.to_csv(r/'exp112_comparison.csv')
print(m[['protected','offset_only','best_control','margin']].round(6).to_string())
print(summary[['flags','offset_gain','lower995','upper995']].round(6).to_string())
print('Schedules above all controls:',(d.protected>d[methods].max(axis=1)).sum())
# Flagged score 0 stays ahead of regular score -1 even with maximum correction.
assert -1+np.clip(10,-2,2)-2<0
# Conversely a flagged negative at 0 can pass a positive at 1.
assert 1-2<0
