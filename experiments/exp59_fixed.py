"""Learned versus frozen sensor histories. Run one dataset and seed per process."""
import os
import sys
from pathlib import Path
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic,random_mix,apply_schedule,hidden_mask,visible_mask
from pfi.history import past_features
from pfi.methods import condition_normalise,_cols
from pfi.strong import kept_sensors
from pfi.evaluate import fit_predict,XGB

def stack(x,y,z):
    m,s=x.mean(0),x.std(0)+1e-9
    model=LogisticRegression(C=.5,max_iter=3000).fit((x-m)/s,y)
    return model.predict_proba((z-m)/s)[:,1]

def run(name,seed):
    assert name in ('ai4i','fd003','fd004')
    ds=load_ai4i() if name=='ai4i' else load_cmapss(name.upper())
    y,u=ds.y,ds.unit
    static=ds.static.astype(float) if name=='ai4i' else pd.get_dummies(ds.static['cond'].astype(str),prefix='cond',dtype=float)
    sch=np.asarray((ai4i_realistic if name=='ai4i' else random_mix)(ds,100+seed))
    raw=apply_schedule(ds.X,sch,ds.groups)
    methods=['current','fixed_history','gated_history','stack_fixed','stack_gated']
    scores=np.full((len(y),5),np.nan)
    flags=np.zeros_like(scores,dtype=bool)
    folds=np.full(len(y),-1)
    assert 5900 <= seed < (5910 if name=='ai4i' else 5903)
    decisions=[]
    fixed=[c for c in raw.columns if c in ('air','proc','wear')] if name=='ai4i' else list(raw.columns)
    assert name!='ai4i' or len(fixed)==3
    def fit(a,b):
        assert not np.intersect1d(u[a],u[b]).size
        x=condition_normalise(raw,ds.static['cond'].to_numpy(),a) if name=='fd004' else raw
        h=past_features(x,u,ds.order,stats=('last','stale'))
        kept=kept_sensors(x,h,y,a)
        out=[]
        decisions.append(dict(seed=seed,outer=k,partition=len(decisions)%5,fixed='|'.join(fixed),learned='|'.join(kept)))
        for cols in ([],fixed,kept):
            f=pd.concat([x,_cols(h,'last',cols),static],axis=1)
            out.append(fit_predict(f.iloc[a],y[a],f.iloc[b],seed,dict(XGB,n_jobs=1))[0])
        return np.column_stack(out)
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,u)):
        inner=list(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr]))
        v=np.full((len(tr),5),np.nan)
        scores[te,:3]=fit(tr,te)
        for a,b in inner:
            v[b,:3]=fit(tr[a],tr[b])
        for j in [1,2]:
            def features(p):
                q=np.clip(p[:,[0,j]],1e-6,1-1e-6)
                z=np.log(q/(1-q))
                return z
            x=features(v)
            scores[te,j+2]=stack(x,y[tr],features(scores[te]))
            for a,b in inner:
                v[b,j+2]=stack(x[a],y[tr[a]],x[b])
        assert np.isfinite(v).all() and (folds[te]==-1).all()
        flags[te]=scores[te]>np.quantile(v[y[tr]==0],.99,axis=0,method='higher')
        folds[te]=k
        print(name,seed,'completed fold',k+1,flush=True)
    assert np.isfinite(scores).all() and (folds>=0).all()
    rows=[]
    for j,m in enumerate(methods):
        row=dict(data=name,seed=seed,method=m,PR_AUC=average_precision_score(y,scores[:,j]),
                 recall=flags[y==1,j].mean(),FA_per100=100*flags[y==0,j].mean())
        if name=='ai4i':
            row.update(hidden=flags[hidden_mask(ds,sch),j].mean(),visible=flags[visible_mask(ds,sch),j].mean())
        rows.append(row)
    stem=f'exp59_{name}_seed{seed}'
    assert len(decisions)==25
    pd.DataFrame(decisions).to_csv(root/'results'/(stem+'_choices.csv'),index=False)
    folder=root/'results'/'predictions'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/(stem+'.npz'),scores=scores,alarm=flags,y=y,unit=u,fold=folds,methods=methods)
    dest=root/'results'/(stem+'.csv')
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.rename(dest)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))

