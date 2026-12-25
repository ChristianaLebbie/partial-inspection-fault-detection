"""Check follow-up scores against prior aggregates and account for all ten variants."""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp78_results.csv').set_index(['model','scope'])
b=pd.read_csv(r/'exp78_ensemble_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp78_ensemble_pairs.csv')
assert len(b)==9 and b.index.is_unique and len(p)==18
pd.testing.assert_frame_equal(a.loc['hard_history'],b.loc['reference'])
assert not p.duplicated(['reference','scope','metric']).any()
for row in p.itertuples():
    col={'early':'strictly_before','window':'tp','false':'fp'}[row.metric]
    assert row.candidate_only+row.both==b.loc[('history',row.scope),col]
    assert row.reference_only+row.both==b.loc[(row.reference,row.scope),col]
    n=row.reference_only+row.candidate_only
    assert n+row.both+row.neither==(6401 if col=='fp' else 664)
    assert abs(row.p_two_sided-(binomtest(row.candidate_only,n).pvalue if n else 1))<1e-9
for (model,scope),x in b.iterrows():
    assert x.k==50 and x.cal_fp<=50 and x.n_cal==6346
    assert x.negatives==6401 and x.positives==664 and x.strictly_before<=x.tp
    assert abs(binomtest(int(x.fp),6401,alternative='less').proportion_ci(.95).high-x.upper95)<1e-9
    for field in ['strictly_before','tp','fp']:
        assert x[field]<=b.loc[(model,'either'),field]
u=pd.concat([a.xs('either',level='scope'),b.xs('either',level='scope').drop('reference').add_prefix('ensemble_',axis=0)])
assert len(u)==10
u['upper10']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/10).high for x in u.fp]
u.to_csv(r/'exp78_all.csv')
print(u[['tp','fp','upper10']].round(6))
