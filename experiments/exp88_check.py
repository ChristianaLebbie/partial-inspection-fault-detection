"""Aggregate audit and calibration boundary tests from repository root."""
import pandas as pd
import numpy as np
from scipy.stats import beta,binom
from scipy.special import logsumexp
from exp88 import cutoff

for n in [97,148,149,455]:
    s=np.arange(n)/n
    y=np.ones(n,bool)
    c=cutoff(s,y,y)
    assert (c<0)==(n<149)
    if c>=0:
        assert binom.cdf(sum(s<c),n,.02)<=.05
    assert cutoff(s,~y,y)<0
v=pd.read_csv('results/exp88_split.csv').iloc[0]
assert v.overlap==0 and v.stop_pos==455 and v.protected==17
for source,fraction,count in [('trucks',53/105,5046),('wafer',.5,6164)]:
    d=pd.read_csv('results/exp88_'+source+'.csv').set_index('rule')
    assert set(d.index)=={'full','minimum','confidence','budget'} and len(d)==4
    a=d.loc['full']
    for r in d.itertuples():
        p,n=r.positive,r.negative
        assert p+n==count and r.tp+r.lost==a.tp and r.fp+r.removed==a.fp
        assert r.lost+r.removed<=r.stopped
        np.testing.assert_allclose([r.saved,r.fpr_upper,r.loss_upper,r.recall_lower,r.alarm_p],
            [r.stopped*fraction/count,beta.ppf(.99,r.fp+1,n-r.fp),beta.ppf(.99,r.lost+1,p-r.lost),
             beta.ppf(.01,r.tp,p-r.tp+1),binom.cdf(0,r.removed,.5)])
    b=d.loc['budget']
    lp=logsumexp(binom.logpmf(np.arange(int(b.stopped),count+1),count,.1/fraction))/np.log(10)
    print(source,'log10 cost p',lp,'lower savings',fraction*beta.ppf(.01,b.stopped,count-b.stopped+1) if b.stopped else 0)
    print('cost,alarm,loss,cap,recall',lp<-2,b.alarm_p<.01,b.loss_upper<.02,b.fpr_upper<.01,b.recall_lower>.10)
assert b.stopped==0 and d.loc['minimum','tp']==657 and d.loc['minimum','fp']==16
