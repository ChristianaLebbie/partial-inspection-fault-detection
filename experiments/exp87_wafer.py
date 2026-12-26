"""Use aeon 1.7.0 and the Wafer archive from Experiment 86."""
import sys,zipfile
import pandas as pd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from aeon.classification.early_classification import TEASER, ProbabilityThresholdEarlyClassifier
from scipy.stats import binomtest

def norm(x):
    a=x.reshape(len(x),-1)
    return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-12)

z=zipfile.ZipFile(sys.argv[1])
train,test=[np.loadtxt(z.open('Wafer_'+s+'.txt')) for s in ('TRAIN','TEST')]
x=train[:,None,1:]
a=test[:,None,1:]
y=(train[:,0]<0).astype(int)
t=test[:,0]<0
def trees():
    return ExtraTreesClassifier(n_estimators=400,random_state=86001,n_jobs=2)
def fire(k,cut):
    return trees().fit(norm(x[:,:,:k]),y).predict_proba(norm(a[:,:,:k]))[:,1]>=cut
go=fire(76,.3325)
ours=go&fire(152,.33)
assert sum(ours&t)==657 and sum(ours&~t)==16 and sum(~go)==5433
rows=[]
# aeon 1.7 TEASER requires at least three points to fit its consecutive count.
for cls,pts in [(ProbabilityThresholdEarlyClassifier,[76,152]),(TEASER,[38,76,152])]:
    model=cls(estimator=make_pipeline(FunctionTransformer(norm),trees()),
              classification_points=pts,n_jobs=1,random_state=86001)
    model.fit(x,y)
    pred,done=model.predict(a)
    assert done.all() and set(pred)=={0,1}
    used=np.array(pts)[model.state_info[:,0].astype(int)]
    assert min(used)>=76
    pred=pred.astype(bool)
    win=int(sum(~t&pred&~ours))
    loss=int(sum(~t&~pred&ours))
    rows.append(dict(method=cls.__name__,tp=sum(t&pred),fp=sum(~t&pred),
        readings=used.mean(),stops=sum(used==76),alarm_removed=win,alarm_added=loss,
        alarm_p=binomtest(win,win+loss).pvalue if win+loss else 1.,
        new_detection=sum(t&ours&~pred),lost_detection=sum(t&~ours&pred)))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('results/exp87_wafer.csv',index=False)
