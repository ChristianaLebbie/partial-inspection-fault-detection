"""Aggregate-only reproducibility and integrity checks."""
from pathlib import Path
from scipy.stats import binomtest,binom
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp78_results.csv').set_index(['model','scope'])
old=pd.read_csv(root/'exp77_results.csv').set_index(['model','scope'])
p=pd.read_csv(root/'exp78_pairs.csv')
assert len(d)==24 and d.index.is_unique and len(p)==63
assert not p.duplicated(['reference','scope','metric']).any()
for m in ['hard_current','hard_history']:
    pd.testing.assert_frame_equal(d.loc[m],old.loc[m])
for (model,scope),a in d.iterrows():
    assert a.negatives==6401 and a.positives==664 and a.n_cal==6346
    assert a.cal_fp<=a.k and binom.cdf(a.k,a.n_cal,.01)<=.05<binom.cdf(a.k+1,a.n_cal,.01)
    assert abs(binomtest(int(a.fp),6401,alternative='less').proportion_ci(.95).high-a.upper95)<1e-9
    assert a.strictly_before<=a.tp
    for c in ['tp','fp','cal_fp','strictly_before']:
        assert a[c]<=d.loc[(model,'either'),c]
for row in p.itertuples():
    col={'window':'tp','early':'strictly_before','false':'fp'}[row.metric]
    assert d.loc[('smooth_balanced_history',row.scope),col]==row.both+row.candidate_only
    assert d.loc[(row.reference,row.scope),col]==row.both+row.reference_only
    n=row.reference_only+row.candidate_only
    assert n+row.both+row.neither==(6401 if col=='fp' else 664)
    assert abs(row.p_two_sided-(binomtest(row.candidate_only,n).pvalue if n else 1))<1e-9

# Family-wise one-sided upper confidence bounds for the eight union risks.
u=d.xs('either',level='scope').copy()
assert len(u)==8
u['upper_family']= [binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/8).high for x in u.fp]
u['fpr']=u.fp/u.negatives
u['recall']=u.tp/u.positives
u['random_tp']=d.xs('random',level='scope').tp
u['time_phase_tp']=d.xs('time_phase',level='scope').tp
u.to_csv(root/'exp78_audit.csv')
print(u[['random_tp','time_phase_tp','tp','strictly_before','fp','upper95','upper_family']].round(5).to_string())
q=p.query("scope=='either' and metric=='early'").sort_values('p_two_sided').copy()
assert len(q)==7
q['holm']=np.minimum(1,np.maximum.accumulate(q.p_two_sided.values*np.arange(7,0,-1)))
q.to_csv(root/'exp78_tests.csv',index=False)
print(q[['reference','candidate_only','reference_only','p_two_sided','holm']].round(5).to_string(index=False))
