"""Independent aggregate checks, from repository root."""
import pandas as pd
from scipy.stats import beta, binom
d=pd.read_csv('results/exp85.csv').set_index('policy')
assert list(d.index)==['fixed2','fixed3','fixed4','fixed5','log','tail']
b=d.iloc[:-1].selection_hits.idxmax()
assert list(d.index[d.selected])==[b]
a=d.loc['tail']
for r in d.itertuples():
    assert r.positive+r.negative+r.excluded==16000
    assert r.tp+r.gained-r.lost==a.tp
    assert abs(r.tp/r.positive-r.recall)<1e-10
    assert abs(r.fp/r.negative-r.fpr)<1e-10
    assert abs(beta.ppf(1-.025/6,r.fp+1,r.negative-r.fp)-r.upper)<1e-9
    assert abs(min(1,2*binom.cdf(min(r.gained,r.lost),r.gained+r.lost,.5))-r.p)<1e-9
r=d.loc[b]
print('baseline',b,'both alarm bounds pass',max(a.upper,r.upper)<.01,
      'primary success',max(a.upper,r.upper)<.01 and r.p<.025 and a.tp>r.tp)
