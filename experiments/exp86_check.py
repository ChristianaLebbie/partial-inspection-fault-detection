"""Reconstruct fixed decisions and verify statistics. Supply the original Wafer ZIP."""
import sys,zipfile
import numpy as np
import pandas as pd
from scipy.stats import binom,beta,zscore
from scipy.special import logsumexp
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from scipy.spatial.distance import cdist

z=zipfile.ZipFile(sys.argv[1])
train,test=[np.loadtxt(z.open('Wafer_'+part+'.txt')) for part in ('TRAIN','TEST')]
assert len(np.unique(np.vstack([train,test])[:,1:],axis=0))==7164
y=train[:,0]<0
truth=test[:,0]<0
d=pd.read_csv('results/exp86.csv').set_index('policy')
t=pd.read_csv('results/exp86_tests.csv').iloc[0]
def replay(k,threshold):
    x=zscore(train[:,1:k+1],axis=1)
    a=zscore(test[:,1:k+1],axis=1)
    def fit(idx):
        return ExtraTreesClassifier(n_estimators=400,n_jobs=2,random_state=86001).fit(x[idx],y[idx])
    oof=np.zeros(len(y))
    for i,j in StratifiedKFold(5,shuffle=True,random_state=86001).split(x,y):
        oof[j]=fit(i).predict_proba(x[j])[:,1]
    assert np.isclose(threshold,np.sort(oof[y])[0 if k==76 else 1])
    return fit(np.arange(len(y))).predict_proba(a)[:,1]>=threshold

go=replay(76,t.prefix_cut)
base=replay(152,t.full_cut)
early=go & base
nn=y[cdist(zscore(test[:,1:],axis=1),zscore(train[:,1:],axis=1)).argmin(1)]
for name,pred in [('early',early),('full',base),('nearest',nn)]:
    r=d.loc[name]
    assert (r.positive,r.negative)==(truth.sum(),(~truth).sum())
    assert (r.tp,r.fp)==(pred[truth].sum(),pred[~truth].sum())
    assert np.isclose(r.fpr_upper,beta.ppf(.9875,r.fp+1,r.negative-r.fp))
    assert np.isclose(r.mean_readings,152-76*r.stops/len(test))
assert d.loc['early','stops']==sum(~go)
assert t.lost==sum(truth & ~go & base)==0
assert t.removed==sum(~truth & ~go & base)==17
assert np.isclose(t.lost_upper,1-.0125**(1/665))
assert np.isclose(t.savings_lower,.5*beta.ppf(.0125,5433,732))
logp=logsumexp(binom.logpmf(np.arange(5433,6165),6164,.2))/np.log(10)
assert logp < -300 and t.cost_p==0  # floating point underflow
p=[binom.cdf(0,17,.5),binom.cdf(0,665,.02),binom.cdf(16,5499,.01)]
np.testing.assert_allclose(p,[t.alarms_p,t.loss_p,t.cap_p],rtol=1e-7,atol=0)
assert max(p)<.0125
print('All four checks pass. log10 cost p',logp,'early abnormal stops',sum(~go & truth))
print('descriptive normal discordance vs NN',sum(~truth & nn & ~early),sum(~truth & ~nn & early))
