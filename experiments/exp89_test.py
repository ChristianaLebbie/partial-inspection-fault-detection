"""Evaluate only the locked pair. Supply validation and test directories."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from exp89 import root,score

validation,folder=map(Path,sys.argv[1:])
lock=pd.read_csv('results/exp89_lock.csv',float_precision='round_trip').set_index('model')
pair=lock.index[lock.selected].tolist()
assert pair==[lock.tp.iloc[:3].idxmax(),lock.tp.iloc[3:].idxmax()]
train=set(pd.read_csv(root/'train_tte.csv').vehicle_id)
valid=set(pd.read_csv(validation/'validation_labels.csv').vehicle_id)
s=score(folder/'test_operational_readouts.csv',folder/'models')
assert not (train&valid or train&set(s.index) or valid&set(s.index))
assert len(s)==5045 and s.index.is_unique
pred=[s[name].to_numpy(dtype=float)>lock.at[name,'cut'] for name in pair]
labels=pd.read_csv(folder/'test_labels.csv').set_index('vehicle_id').class_label
assert labels.index.is_unique and set(labels.index)==set(s.index) and labels.isin(range(5)).all()
y=labels.loc[s.index].to_numpy()>0
p,n=int(y.sum()),int(sum(~y))
rows=[]
for name,a in zip(pair,pred):
    tp,fp=int(sum(a&y)),int(sum(a&~y))
    rows.append(dict(model=name,positive=p,negative=n,tp=tp,fp=fp,recall=tp/p,fpr=fp/n,
        upper=binomtest(fp,n,alternative='less').proportion_ci(.99).high,
        lower=binomtest(tp,p,alternative='greater').proportion_ci(.99).low))
ref,new=pred
win=int(sum(new&~ref&y))
loss=int(sum(ref&~new&y))
pv=binomtest(win,win+loss).pvalue if win+loss else 1.
boot=np.random.default_rng(89001).multinomial(p,np.array([win,loss,p-win-loss])/p,50000)
lo,hi=np.quantile((boot[:,0]-boot[:,1])/p,[.01,.99])
d=pd.DataFrame(rows)
tests=dict(gain=win,loss=loss,p=pv,low=lo,high=hi,overlap=0,
    passes=bool(d.upper.max()<.01 and d.lower.iloc[1]>.10 and win>loss and pv<.02))
d.to_csv('results/exp89_test.csv',index=False)
pd.DataFrame([tests]).to_csv('results/exp89_tests.csv',index=False)
print(d.to_string(index=False),tests)
