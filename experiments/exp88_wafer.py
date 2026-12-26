"""From repository root run python experiments/exp88_wafer.py PATH_TO_WAFER_ZIP."""
import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from exp88 import cutoff,report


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
    return model.fit(a,y),oof

prefix,q=train(76)
full,f=train(152)
cuts=dict(full=-1.,minimum=q[y].min(),confidence=.15,budget=cutoff(q,f>=.33,y))
a,t=read('TEST',6164)
report('wafer',t,full.predict_proba(segment(a,152))[:,1]>=.33,
       prefix.predict_proba(segment(a,76))[:,1],cuts,.5)
