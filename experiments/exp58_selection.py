"""Reconstruct AI4I outer-fold gate decisions, without fitting classifiers."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import numpy as np
import pandas as pd
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic,apply_schedule
from pfi.history import past_features
from pfi.strong import kept_sensors,evidence_table
ds=load_ai4i()
rows=[]
for i in range(10):
    with np.load(root/f'results/predictions/exp58_ai4i_seed{i}.npz') as z:
        assert np.array_equal(z['unit'],ds.unit) and np.array_equal(z['y'],ds.y)
        fold=z['fold']
    x=apply_schedule(ds.X,np.asarray(ai4i_realistic(ds,100+i)),ds.groups)
    h=past_features(x,ds.unit,ds.order,stats=('last','stale'))
    for k in range(5):
        train=np.flatnonzero(fold!=k)
        keep=kept_sensors(x,h,ds.y,train)
        evidence=evidence_table(x,h,ds.y,train)
        for c in x.columns:
            rows.append(dict(seed=i,fold=k,sensor=c,retained=int(c in keep),undefined=int(pd.isna(evidence.loc[c,'E']))))
frame=pd.DataFrame(rows)
print(frame.groupby('sensor')[['retained','undefined']].sum())
frame.to_csv(root/'results/exp58_ai4i_selection.csv',index=False)
