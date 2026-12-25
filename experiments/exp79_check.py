"""Aggregate-only checks and multiple comparison analysis for Experiment 79."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binom, binomtest
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp79_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp79_pairs.csv')
old=pd.read_csv(r/'exp78_ensemble_results.csv').set_index(['model','scope'])
cross=pd.read_csv(r/'exp78_ensemble_pairs.csv').query("reference=='current'")
assert len(d)==27 and d.index.is_unique and len(p)==180
assert not p.duplicated(['candidate','reference','scope','metric']).any()
pd.testing.assert_frame_equal(d.loc[old.index],old,check_dtype=False)
for t in cross.itertuples():
    metric={'false':'fp','window':'tp','early':'strictly_before'}[t.metric]
    assert d.at[('unadjusted',t.scope),metric]==t.both+t.candidate_only+t.reference_only
for (model,scope),a in d.iterrows():
    assert a.negatives==6401 and a.positives==664 and a.n_cal==6346
    assert a.strictly_before<=a.tp
    if model!='unadjusted':
        assert a.cal_fp<=a.k and binom.cdf(a.k,a.n_cal,.01)<=.05<binom.cdf(a.k+1,a.n_cal,.01)
        assert d.loc[model,'cutoff'].nunique()==1
    assert abs(binomtest(int(a.fp),6401,alternative='less').proportion_ci(.95).high-a.upper95)<1e-9
    for c in ['tp','fp','cal_fp','strictly_before']:
        assert a[c]<=d.loc[(model,'either'),c]
for x in p.itertuples():
    c={'false':'fp','window':'tp','early':'strictly_before'}[x.metric]
    assert x.candidate_only+x.both==d.at[(x.candidate,x.scope),c]
    assert x.reference_only+x.both==d.at[(x.reference,x.scope),c]
    n=x.candidate_only+x.reference_only
    assert n+x.both+x.neither==(6401 if c=='fp' else 664)
    assert abs((binomtest(x.candidate_only,n).pvalue if n else 1)-x.p_two_sided)<1e-9
u=d.xs('either',level='scope').copy()
u['random']=d.xs('random',level='scope').strictly_before
u['phase']=d.xs('time_phase',level='scope').strictly_before
u['fpr']=u.fp/u.negatives
u['sensitivity']=u.strictly_before/u.positives
u['upper9']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/9).high for x in u.fp]
u.to_csv(r/'exp79_audit.csv')
q=p.query("metric=='early' and scope=='either' and reference!='unadjusted'").sort_values('p_two_sided').copy()
assert len(q)==15
q['holm']=np.minimum(1,np.maximum.accumulate(q.p_two_sided.values*np.arange(15,0,-1)))
q.to_csv(r/'exp79_tests.csv',index=False)
print(u[['random','phase','strictly_before','fp','fpr','upper95','upper9']].round(6))
print(q.query("reference=='history'").to_string(index=False))
