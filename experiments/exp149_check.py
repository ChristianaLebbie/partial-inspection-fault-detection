"""Check all conditions, controls and paired warning counts."""
from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp149_audit.csv')
c=pd.read_csv(r/'exp149_thresholds.csv')
k=['j','dirty']
old=pd.read_csv(r/'exp147_results.csv').query("mode=='budget008'").set_index(k).sort_index()
assert len(a)==120 and not a.duplicated(k+['method']).any()
assert len(c)==240 and not c.duplicated(['method','fold','j','dirty','near']).any()
assert (c.budget==c.negatives//125).all()
assert np.isfinite(c.cutoff).all()
base=a.query("method=='baseline'").set_index(k).sort_index()
assert base.first_lost.sum()==2705 and base.lost.sum()==107193 and base.fp.sum()==2407
a=pd.concat([a,pd.read_csv(r/'exp149_followup_audit.csv')])
c=pd.concat([c,pd.read_csv(r/'exp149_followup_thresholds.csv')])
assert len(a)==210 and not a.duplicated(k+['method']).any()
assert len(c)==420 and not c.duplicated(['method','fold','j','dirty','near']).any()
for name,g in a.groupby('method'):
    cc=c[c.method==name]
    budget={'budget006':6,'budget005':5,'budget004':4}.get(name,8)
    assert (cc.budget==cc.negatives*budget//1000).all()
    assert len(cc)==60 and np.isfinite(cc.cutoff).all()
    t=g.set_index(k).sort_index()
    assert t.index.equals(old.index)
    for col in ['n','first','near']:
        assert (t[col]==old[col]).all()
    assert (t.positive==base.positive).all()
    assert (t.tp+t.lost==old.tp+old.lost).all()
    assert (t.first_lost<=t.lost).all() and (t.first_lost<=t['first']).all()
    rates=[t.fp/t.n,t.near_fp/t.near,(t.fp-t.near_fp)/(t.n-t.near)]
    for x,col in zip(rates,['fpr','near_rate','far_rate']):
        assert np.allclose(x,t[col])
    diff=base.first_lost-t.first_lost
    print(name,t[['first_lost','lost','tp','fp']].sum().to_dict(),
          'pass',[int((x<=.01).sum()) for x in rates],
          'max %',[round(x.max()*100,5) for x in rates],
          'better/equal/worse',[(diff>0).sum(),(diff==0).sum(),(diff<0).sum()])


