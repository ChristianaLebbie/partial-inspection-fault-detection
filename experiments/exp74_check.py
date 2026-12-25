"""Aggregate checks. Optional --ai4i reads existing private Experiment 69 scores."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.stats import binom
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp74_folds.csv')
assert len(d)==2568 and not d.duplicated(['dataset','seed','fold','policy','groups']).any()
assert (d.active==(d.policy!='np95')).all()
assert (d[d.active].tp<=d[d.active].positives).all()
assert (d[d.active].fp<=d[d.active].negatives).all()
assert (d[d.impossible].tp==0).all() and (d[d.impossible].acquired==0).all()
assert (d[~d.active].deferred==(d.positives+d.negatives)[~d.active]).all()
assert (d.local_neg<299).all() and .99**299<=.05<.99**298
r=pd.read_csv(root/'exp74_summary.csv')
assert len(r)==648
assert (r[r.seed==0].positives==408).all()
s=r[r.seed>0].groupby(['dataset','groups','policy'])
assert s.size().eq(20).all()
v=s.agg(positives=('positives','first'),negatives=('negatives','first'),mean_tp=('tp','mean'),
    mean_fp=('fp','mean'),max_fp=('fp','max'),mean_recall=('recall','mean'),
    min_recall=('recall','min'),max_recall=('recall','max'),blocked_folds=('impossible','sum'),
    avg_acquisitions=('acquired','mean'))
v.to_csv(root/'exp74_comparison.csv')
print(v.xs('margin',level='policy').round(3).to_string())
if '--ai4i' in sys.argv:
    records=[]
    for path in sorted((root/'predictions').glob('exp69_base_*.npz')):
        with np.load(path) as z:
            assert z['methods'][4]=='learned'
            for k in range(5):
                cal=z['normal'+str(k)][:,4]
                ix=z['fold']==k
                y=z['y'][ix].astype(bool)
                p=z['scores'][ix,4]
                rank=int(binom.ppf(.05,len(cal),.01))-1
                assert rank>=0 and binom.cdf(rank,len(cal),.01)<=.05
                for name,j in [('empirical',len(cal)//100),('np95',rank)]:
                    alarm=p>np.sort(cal)[-1-j]
                    records.append(dict(run=path.stem,fold=k,method=name,n_cal=len(cal),
                        positives=y.sum(),negatives=(~y).sum(),tp=(alarm&y).sum(),fp=(alarm&~y).sum()))
    a=pd.DataFrame(records)
    assert len(a)==100
    a.to_csv(root/'exp74_ai4i.csv',index=False)
    b=a.groupby(['method','run']).sum()
    assert (b.positives==348).all() and (b.negatives==9652).all()
    print(b.groupby(level=0).agg({'tp':'mean','fp':['mean','max']}))
