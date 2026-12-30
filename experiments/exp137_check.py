from pathlib import Path
import pandas as pd
from scipy.stats import binom
r=Path(__file__).resolve().parents[1]/'results'
t=pd.read_csv(r/'exp137_rates.csv')
b=t.query("method=='original'").set_index(['group','sample'])
assert len(t)==48
for z in t.itertuples():
    base=b.loc[z.group,z.sample]
    assert z.tp==base.tp+z.recovered-z.lost and z.fp==base.fp+z.added-z.cleared
    if z.method!='development_80_20': assert z.lost==z.cleared==0
    if z.method=='buffered' and z.group=='recalibration': assert z.fp/z.negatives<=.005
for k,truth in [('corrupted',(32022,8159)),('unaltered',(2163,482))]:
    tmp=b.reset_index().query("group!='development' and sample==@k")
    assert tuple(tmp[['tp','fp']].sum())==truth
p=pd.read_csv(r/'exp137_pooled.csv')
assert len(p)==2 and p.lost.eq(0).all()
assert binom.cdf(p.allowed.iloc[0],707,.01)<=.05<binom.cdf(p.allowed.iloc[0]+1,707,.01)
print(t.query("method=='buffered'").to_string(index=False))
print(p.to_string(index=False))

