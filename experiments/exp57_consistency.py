"""Exploratory paired comparison of saved nested-fit scores. No model selection."""
import os,sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from pfi.data import load_ai4i,load_cmapss
from pfi.data_scania import load_scania
import numpy as np
import pandas as pd
base=root/'results'
methods=['SELECT','STACK_CHS','AVG_CHS','expert_H','expert_S']
rows=[]
for name in ['ai4i','fd001','fd002','fd003','fd004','scania']:
    ds=load_ai4i() if name=='ai4i' else load_scania(100_000,24) if name=='scania' else load_cmapss(name.upper())
    y=ds.y
    u=np.unique(ds.unit,return_inverse=True)[1]
    n=u.max()+1
    rng=np.random.default_rng(5712)
    W=[np.ones(n,dtype=int)]
    while len(W)<1001:
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        if w[u[y==1]].sum() and w[u[y==0]].sum():W.append(w)
    W=np.asarray(W,dtype=np.int32)
    table=pd.read_csv(base/f'exp57_{name}.csv')
    allscores=[]
    for m in methods:
        ap=[]
        for seed in range(10 if name=='ai4i' else 3):
            with np.load(base/'predictions'/f'exp57_{name}_{m}_s{seed}.npz') as z:p=z['p']
            order=np.argsort(-p,kind='stable')
            ends=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
            pos=np.flatnonzero(y[order]==1)
            last=ends[np.searchsorted(ends,pos)]
            vals=[]
            for block in np.array_split(W,63):
                obs=block[:,u[order]]
                total=obs.cumsum(1,dtype=np.int32)[:,last]
                hits=obs[:,pos]
                tp=hits.cumsum(1,dtype=np.int32)[:,np.searchsorted(pos,last,side='right')-1]
                vals.extend((hits*tp/np.maximum(total,1)).sum(1)/hits.sum(1))
            assert abs(vals[0]-table[(table.seed==seed)&(table.method==m)].PR_AUC.item())<1e-10
            ap.append(vals)
        allscores.append(np.mean(ap,axis=0))
    for j in range(1,len(methods)):
        diff=allscores[0]-allscores[j]
        lo,hi=np.quantile(diff[1:],[.025,.975])
        rows.append(dict(dataset=name,baseline=methods[j],selected=allscores[0][0],reference=allscores[j][0],delta=diff[0],lo=lo,hi=hi))
    print(name,'done',flush=True)
pd.DataFrame(rows).to_csv(base/'exp57_consistency.csv',index=False)
