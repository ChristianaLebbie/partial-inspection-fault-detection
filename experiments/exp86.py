"""From repository root run python experiments/exp86.py PATH_TO_WAFER_ZIP."""
import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from scipy.stats import binomtest

path=Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='06032db83b3f6f3f39ef4b65433061dde9b2593b956caa1ad1ae9ad260a36be4'
z=zipfile.ZipFile(path)
def read(which,n):
    a=np.loadtxt(z.open('Wafer_'+which+'.txt'))
    assert a.shape==(n,153) and set(a[:,0])=={-1,1} and np.isfinite(a).all()
    return a[:,1:],a[:,0]==-1

def segment(x,k):
    a=x[:,:k]
    return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-12)

x,y=read('TRAIN',1000)
cv=StratifiedKFold(5,shuffle=True,random_state=86001)
def train(k):
    a=segment(x,k)
    model=ExtraTreesClassifier(n_estimators=400,random_state=86001,n_jobs=2)
    oof=cross_val_predict(model,a,y,cv=cv,method='predict_proba')[:,1]
    rank=0 if k==76 else int(y.sum()-np.ceil(.98*y.sum()))
    return model.fit(a,y),np.sort(oof[y])[rank]

prefix,low=train(76)
full,high=train(152)
nearest=KNeighborsClassifier(n_neighbors=1,algorithm='brute').fit(segment(x,152),y)
print('Frozen cutoffs',low,high,flush=True)
test,label=read('TEST',6164)
keep=~pd.DataFrame(np.vstack([x,test])).duplicated().to_numpy()[len(x):]
test,label=test[keep],label[keep]
stop=prefix.predict_proba(segment(test,76))[:,1]<low
all_points=segment(test,152)
base=full.predict_proba(all_points)[:,1]>=high
candidate=base & ~stop
nn=nearest.predict(all_points)
assert not (candidate & ~base).any()
alpha=.0125
def upper(k,n):
    return binomtest(k,n,alternative='less').proportion_ci(1-alpha).high

rows=[]
for name,a,s in [('full',base,np.zeros_like(stop)),('early',candidate,stop),('nearest',nn,np.zeros_like(stop))]:
    n=len(a)
    neg=int((~label).sum())
    fp=int(a[~label].sum())
    rows.append(dict(policy=name,excluded=int((~keep).sum()),positive=n-neg,negative=neg,
                     tp=int(a[label].sum()),fp=fp,recall=a[label].mean(),fpr=fp/neg,
                     fpr_upper=upper(fp,neg),stops=s.sum(),mean_readings=152-76*s.mean()))
d=pd.DataFrame(rows)
lost=int(((base & stop)&label).sum())
removed=int(((base & stop)&~label).sum())
tests=dict(prefix_cut=low,full_cut=high,lost=lost,removed=removed,
           lost_upper=upper(lost,int(label.sum())),
           savings_lower=.5*(1-upper(int((~stop).sum()),len(label))),
           cost_p=binomtest(int(stop.sum()),len(label),.2,alternative='greater').pvalue,
           alarms_p=2.**(-removed),
           loss_p=binomtest(lost,int(label.sum()),.02,alternative='less').pvalue,
           cap_p=binomtest(int(candidate[~label].sum()),neg,.01,alternative='less').pvalue)
d.to_csv('results/exp86.csv',index=False)
pd.DataFrame([tests]).to_csv('results/exp86_tests.csv',index=False)
print(d.to_string(index=False))
print(tests)
