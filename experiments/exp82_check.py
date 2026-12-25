"""Validate aggregate counts, exact risks and paired sensitivity comparisons."""
from pathlib import Path
from scipy.stats import binomtest
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp82_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp82_pairs.csv')
old=pd.read_csv(r/'exp81_supplements.csv').set_index('rule')
assert len(d)==54 and d.index.is_unique and len(p)==477
assert not p.duplicated(['model','scope','metric','reference']).any()
for model,key in [('exp80','exp80'),('exp81','current_30')]:
    for scope,col in [('random','random'),('time_phase','phase'),('either','early')]:
        assert d.at[(model,scope),'tp']==old.at[key,col]
    for col in ['fp','lead6']:
        assert d.at[(model,'either'),col]==old.at[key,col]
for (model,scope),row in d.iterrows():
    assert row.n_pos==664 and row.n_neg==6401 and row.lead6<=row.tp
    if row.joint_calibration: assert row.cal_fp<=50
    assert abs(binomtest(int(row.fp),6401,alternative='less').proportion_ci(.95).high-row.upper95)<1e-9
    for col in ['tp','fp','lead6','cal_fp']:
        assert row[col]<=d.at[(model,'either'),col]<=sum(d.at[(model,x),col] for x in ['random','time_phase'])
for row in p.itertuples():
    col={'early':'tp','lead6':'lead6','false':'fp'}[row.metric]
    assert row.gained+row.both==d.at[(row.model,row.scope),col]
    assert row.lost+row.both==d.at[(row.reference,row.scope),col]
    n=row.gained+row.lost
    assert n+row.both+row.neither==(6401 if col=='fp' else 664)
    assert abs(row.p-(binomtest(row.gained,n).pvalue if n else 1))<1e-9
a=d.xs('either',level='scope').copy()
a['random']=d.xs('random',level='scope').tp
a['phase']=d.xs('time_phase',level='scope').tp
a['fpr']=a.fp/a.n_neg
a['recall']=a.tp/a.n_pos
a['upper18']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/18).high for x in a.fp]
a.to_csv(r/'exp82_audit.csv')
q=p.query("scope=='either' and metric=='early' and reference=='exp81'").sort_values('p').copy()
assert len(q)==17
q['holm17']=np.minimum(1,np.maximum.accumulate(q.p.values*np.arange(17,0,-1)))
q.to_csv(r/'exp82_tests.csv',index=False)
print(a[['random','phase','tp','lead6','fp','upper95','upper18']].round(5).to_string())
