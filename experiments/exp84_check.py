"""Verify counts against prior reports. Requires aggregate tables only."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest,binom
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp84_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp84_pairs.csv')
old=pd.read_csv(r/'exp82_results.csv').set_index(['model','scope'])
assert d.index.is_unique and len(d)==63 and len(p)==540
assert not p.duplicated(['model','reference','scope','metric']).any()
for name,ref in [('exp82','add_truck10'),('exp81','exp81'),('exp80','exp80'),('truck','truck'),('exp79','exp79')]:
    for scope in ['random','phase','either']:
        a=d.loc[name,scope]
        b=old.loc[ref,'time_phase' if scope=='phase' else scope]
        assert (a.fp,a.early,a.lead6)==(b.fp,b.tp,b.lead6)
prior=pd.read_csv(r/'exp83_results.csv').set_index(['model','scope'])
for scope in ['random','phase','either']:
    for col in ['early','fp','lead6']:
        assert d.at[('exp83',scope),col]==prior.at[('repeat10',scope),col]
for (model,scope),a in d.iterrows():
    assert a.negative==6401 and a.positive==664 and a.lead6<=a.early
    if a.shared:
        assert a.n_cal in (5146,6346) and binom.cdf(a.cal_fp,a.n_cal,.01)<=.05
    assert abs(binomtest(int(a.fp),6401,alternative='less').proportion_ci(.95).high-a.upper95)<1e-9
    for f in ['early','fp','lead6']:
        assert a[f]<=d.at[(model,'either'),f]<=sum(d.at[(model,k),f] for k in ['random','phase'])
for t in p.itertuples():
    c='fp' if t.metric=='false' else t.metric
    assert d.at[(t.model,t.scope),c]==t.gained+t.both
    assert d.at[(t.reference,t.scope),c]==t.lost+t.both
    n=t.gained+t.lost
    assert t.both+t.neither+n==(6401 if c=='fp' else 664)
    assert abs(t.p-(binomtest(t.gained,n).pvalue if n else 1))<1e-9
a=d.xs('either',level='scope').copy()
a['random']=d.xs('random',level='scope').early
a['phase']=d.xs('phase',level='scope').early
a['sensitivity']=a.early/a.positive
a['fpr']=a.fp/a.negative
a['upper21']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/21).high for x in a.fp]
a['passes']=(a.early>=41)&(a.upper21<.01)
a.to_csv(r/'exp84_audit.csv')
q=p.query("reference=='exp83' and scope=='either' and metric=='early'").sort_values('p').copy()
assert len(q)==20
q['holm20']=np.minimum(1,np.maximum.accumulate(q.p.values*np.arange(20,0,-1)))
q.to_csv(r/'exp84_tests.csv',index=False)
print(a[['random','phase','early','lead6','fp','fpr','upper21','passes']].round(6).to_string())
