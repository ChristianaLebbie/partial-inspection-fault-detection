"""Aggregate-only reproducibility and integrity checks."""
from pathlib import Path
from scipy.stats import binomtest,binom
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp77_results.csv').set_index(['model','scope'])
old=pd.read_csv(root/'exp76_results.csv').set_index(['model','scope'])
p=pd.read_csv(root/'exp77_pairs.csv')
assert len(d)==18 and d.index.is_unique and len(p)==45
assert not p.duplicated(['reference','scope','metric']).any()
for m in ['current','history']:
    pd.testing.assert_frame_equal(d.loc[m+'76'],old.loc[m])
for (model,scope),a in d.iterrows():
    assert a.negatives==6401 and a.positives==664 and a.n_cal==6346
    assert a.cal_fp<=a.k and binom.cdf(a.k,a.n_cal,.01)<=.05<binom.cdf(a.k+1,a.n_cal,.01)
    assert abs(binomtest(int(a.fp),6401,alternative='less').proportion_ci(.95).high-a.upper95)<1e-9
    assert a.strictly_before<=a.tp
    for c in ['tp','fp','cal_fp','strictly_before']:
        assert a[c]<=d.loc[(model,'either'),c]
for row in p.itertuples():
    col={'window':'tp','early':'strictly_before','false':'fp'}[row.metric]
    assert d.loc[('hard_history',row.scope),col]==row.both+row.candidate_only
    assert d.loc[(row.reference,row.scope),col]==row.both+row.reference_only
    n=row.reference_only+row.candidate_only
    assert n+row.both+row.neither==(6401 if col=='fp' else 664)
    assert abs(row.p_two_sided-(binomtest(row.candidate_only,n).pvalue if n else 1))<1e-9
b=pd.read_csv(root/'exp77_ai4i.csv').set_index('measure')
assert len(b)==10 and (b.lower<=b.estimate).all() and (b.upper>=b.estimate).all()
z=pd.read_csv(root/'exp71_differences.csv').query("dataset=='AI4I' and reference=='current'")
for sch,g in z.groupby('schedule'):
    assert len(g)==5
    for metric,value in {'hidden_pp':g.hidden_pct,'visible_pp':g.visible_pct,
        'fp_per100':g.fa100,'recall_pp':g.tp*100/348,'extra_readings_per_visit':g.readings/10000}.items():
        assert np.isclose(b.at[sch+'_'+metric,'estimate'],value.mean())
print('Verified both Experiment 76 controls, 18 operating points, 45 paired tables and 10 AI4I effects.')
