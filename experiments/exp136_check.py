"""Check replay, matched budgets, transition identities and paired differences."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
s=pd.read_csv(r/'exp136_results.csv')
p=pd.read_csv(r/'exp136_pairs.csv')
b=pd.read_csv(r/'exp134_policy.csv').query("method=='original'").groupby('kind').sum(numeric_only=True)
assert len(s)==80 and len(p)==14
assert s.lost.eq(0).all()
for row in s.itertuples():
    ref=b.drop('clean').sum() if row.sample=='corrupted' else b.loc['clean' if row.sample=='unaltered' else row.sample]
    assert row.positive==ref.positive and row.negative==ref.n-ref.positive
    assert row.tp-row.rescued==ref.tp and row.fp-row.added==ref.fp
    if row.mode=='matched' and row.sample=='corrupted':
        assert row.fp==row.negative//100
t=s.query("sample=='corrupted'").set_index(['mode','method'])
for row in p.itertuples():
    assert t.loc[(row.mode,'combined'),'tp']-t.loc[(row.mode,row.control),'tp']==row.delta
    assert row.adjusted_lo<=row.lo<=row.hi<=row.adjusted_hi
print('All identities verified')
print(s.query("method=='combined'").to_string(index=False))

