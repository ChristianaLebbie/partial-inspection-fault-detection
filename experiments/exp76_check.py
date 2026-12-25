"""Audit the published aggregate comparisons without access to the fleet."""
import pandas as pd
from scipy.stats import binomtest,binom
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp76_results.csv').set_index(['model','scope'])
p=pd.read_csv(r/'exp76_pairs.csv')
old=pd.read_csv(r/'exp75_trucks.csv').query("method=='joint'").set_index('scope')
assert d.index.is_unique and len(d)==12 and len(p)==27
assert not p.duplicated(['reference','scope','metric']).any()
for schedule in ['random','time_phase']:
    a=d.loc['exp75',schedule]
    b=old.loc[schedule]
    assert a.fp==b.fp and a.tp==b.tp and abs(a.cutoff-b.cutoff_A)<1e-9
for (name,scope),row in d.iterrows():
    assert row.cal_fp<=row.k and row.n_cal==6346 and row.negatives==6401 and row.positives==664
    assert binom.cdf(row.k,row.n_cal,.01)<=.05<binom.cdf(row.k+1,row.n_cal,.01)
    assert row.strictly_before<=row.tp<=row.positives
    assert abs(binomtest(int(row.fp),6401,alternative='less').proportion_ci(.95).high-row.upper95)<1e-9
    for field in ['tp','strictly_before','fp','cal_fp']:
        assert row[field]<=d.loc[(name,'either'),field]
for t in p.itertuples():
    col={'window':'tp','early':'strictly_before','false':'fp'}[t.metric]
    assert t.history_only+t.both==d.loc[('history',t.scope),col]
    assert t.reference_only+t.both==d.loc[(t.reference,t.scope),col]
    assert t.history_only+t.both+t.reference_only+t.neither==(6401 if col=='fp' else 664)
    n=t.history_only+t.reference_only
    assert abs((binomtest(t.history_only,n).pvalue if n else 1)-t.p_two_sided)<1e-9
print('Verified the Experiment 75 replay, ranks, upper bounds and 27 paired tables.')
