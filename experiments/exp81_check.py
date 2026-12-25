"""Verify all aggregates without local vehicle records."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest,binom
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp81_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp81_pairs.csv')
old=pd.read_csv(r/'exp80_results.csv').set_index(['model','scope'])
add=pd.read_csv(r/'exp80_additive.csv').query("addition=='context'").set_index('scope')
assert d.index.is_unique and len(d)==42 and len(p)==243
assert not p.duplicated(['model','reference','scope','metric']).any()
for model in ['current','history','context','exp79']:
    pd.testing.assert_frame_equal(d.loc[model,old.columns.drop('k')],old.loc[model].drop(columns='k'),check_dtype=False)
for c in ['fp','tp','strictly_before','lead6']:
    pd.testing.assert_series_equal(d.loc['exp80',c].sort_index(),add[c].sort_index(),check_dtype=False)
assert binom.cdf(50,6346,.01)<=.05<binom.cdf(51,6346,.01)
for (key,path),x in d.iterrows():
    assert x.n_cal==6346 and x.positives==664 and x.negatives==6401
    assert x.lead6<=x.strictly_before<=x.tp
    if x.shared:
        assert x.cal_fp<=50 and d.loc[key,'cutoff'].nunique()==1
    assert abs(binomtest(int(x.fp),6401,alternative='less').proportion_ci(.95).high-x.upper95)<1e-9
    for c in ['fp','tp','strictly_before','lead6','cal_fp']:
        assert x[c]<=d.at[(key,'either'),c]<=sum(d.at[(key,j),c] for j in ['random','time_phase'])
for x in p.itertuples():
    c={'early':'strictly_before','lead6':'lead6','false':'fp'}[x.metric]
    assert x.candidate_only+x.both==d.at[(x.model,x.scope),c]
    assert x.reference_only+x.both==d.at[(x.reference,x.scope),c]
    n=x.candidate_only+x.reference_only
    assert n+x.both+x.neither==(6401 if c=='fp' else 664)
    assert abs(x.p-(binomtest(x.candidate_only,n).pvalue if n else 1))<1e-9
a=d.xs('either',level='scope').copy()
a['random']=d.xs('random',level='scope').strictly_before
a['phase']=d.xs('time_phase',level='scope').strictly_before
a['fpr']=a.fp/a.negatives
a['sensitivity']=a.strictly_before/a.positives
a['upper14']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/14).high for x in a.fp]
a.to_csv(r/'exp81_audit.csv')
q=p.query("metric=='early' and scope=='either' and reference=='exp80'").sort_values('p').copy()
assert len(q)==9
q['holm']=np.minimum(1,np.maximum.accumulate(q.p.values*np.arange(9,0,-1)))
q.to_csv(r/'exp81_tests.csv',index=False)
print(a[['random','phase','strictly_before','lead6','fp','fpr','upper14']].round(6).to_string())
print(q.to_string(index=False))
