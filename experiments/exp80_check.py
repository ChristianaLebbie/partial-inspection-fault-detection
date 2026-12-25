"""Aggregate-only replay checks for Experiment 80. No truck files required."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom,binomtest
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp80_results.csv').set_index(['model','scope'])
pairs=pd.read_csv(r/'exp80_pairs.csv')
old=pd.read_csv(r/'exp79_results.csv').set_index(['model','scope'])
assert len(d)==24 and d.index.is_unique and len(pairs)==420
assert not pairs.duplicated(['candidate','reference','scope','metric']).any()
for model,ref in [('exp79','max'),('current','current'),('history','history')]:
    pd.testing.assert_frame_equal(d.loc[model].drop(columns='lead6'),old.loc[ref],check_dtype=False)
for (model,scope),a in d.iterrows():
    assert a.negatives==6401 and a.positives==664 and a.n_cal==6346
    assert a.lead6<=a.strictly_before<=a.tp
    assert a.cal_fp<=a.k and binom.cdf(a.k,a.n_cal,.01)<=.05<binom.cdf(a.k+1,a.n_cal,.01)
    assert d.loc[model,'cutoff'].nunique()==1
    assert abs(binomtest(int(a.fp),6401,alternative='less').proportion_ci(.95).high-a.upper95)<1e-9
    for c in ['tp','fp','cal_fp','strictly_before','lead6']:
        assert a[c]<=d.loc[(model,'either'),c]<=d.loc[(model,'random'),c]+d.loc[(model,'time_phase'),c]
for t in pairs.itertuples():
    c={'false':'fp','window':'tp','early':'strictly_before','lead6':'lead6'}[t.metric]
    assert t.candidate_only+t.both==d.at[(t.candidate,t.scope),c]
    assert t.reference_only+t.both==d.at[(t.reference,t.scope),c]
    n=t.candidate_only+t.reference_only
    assert n+t.both+t.neither==(6401 if c=='fp' else 664)
    assert abs((binomtest(t.candidate_only,n).pvalue if n else 1)-t.p_two_sided)<1e-9
u=d.xs('either',level='scope').copy()
u['random']=d.xs('random',level='scope').strictly_before
u['phase']=d.xs('time_phase',level='scope').strictly_before
u['fpr']=u.fp/u.negatives
u['sensitivity']=u.strictly_before/u.positives
u['upper8']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/8).high for x in u.fp]
u.to_csv(r/'exp80_audit.csv')
q=pairs.query("metric=='early' and scope=='either' and reference in ['current','history','exp79']").sort_values('p_two_sided').copy()
assert len(q)==15
q['holm']=np.minimum(1,np.maximum.accumulate(q.p_two_sided.values*np.arange(15,0,-1)))
q.to_csv(r/'exp80_tests.csv',index=False)
print(u[['random','phase','strictly_before','lead6','fp','fpr','upper95','upper8']].round(6).to_string())
print(q.query("reference=='exp79'").to_string(index=False))
