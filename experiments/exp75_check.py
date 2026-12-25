"""Check aggregate Experiment 75 results without raw vehicle records."""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest,binom
from math import isclose
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp75_trucks.csv')
assert len(d)==24 and not d.duplicated(['method','scope']).any()
for row in d.itertuples():
    assert row.fit_trucks+row.calibration_trucks+row.test_negative+row.test_repaired==23550
    assert isclose(row.fp/row.test_negative,row.fpr)
    assert isclose(row.tp/row.test_repaired,row.recall)
    u=binomtest(row.fp,row.test_negative,alternative='less').proportion_ci(.95).high
    assert abs(u-row.upper95)<1e-9
for method,rows in d.groupby('method'):
    a=rows.set_index('scope')
    assert set(a.index)=={'A','B','C','any','random','time_phase'}
    for metric in ['fp','tp','cal_fp']:
        assert a[metric].max()==a.at['any',metric]
        assert a.at['any',metric]<=a.loc[['A','B','C'],metric].sum()
    assert a.at['any','fp']<=a.loc[['A','B','C'],'fp'].sum()
x=d.query("method=='joint' and scope=='any'").iloc[0]
for k,groups in [(x.k_joint,1),(x.k_bonf,3)]:
    assert binom.cdf(k,x.cal_negative,.01/groups)<=.05/groups<binom.cdf(k+1,x.cal_negative,.01/groups)
assert x.cal_fp<=x.k_joint
assert (d.query("method=='bonferroni' and scope in ['A','B','C']").cal_fp<=x.k_bonf).all()
print('All scope, rank, denominator and exact interval checks passed.')
print('Joint calibration violation bound',binom.cdf(x.k_joint,x.cal_negative,.01))
print('One-sided test against 1%',binomtest(x.fp,x.test_negative,.01,alternative='less').pvalue)
