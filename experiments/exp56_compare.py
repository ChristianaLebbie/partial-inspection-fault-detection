"""Experiment 56, Addendum 2. Run after exp56_resume finishes training."""
from pathlib import Path
import sys, re
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pfi.data_scania import load_scania
from pfi.runner import RES, PRED

def ranked(y, p, ids):
    # Include all equal scores at each threshold, including tied negatives.
    order=np.argsort(-p,kind="stable")
    pos=np.flatnonzero(y[order])
    ends=np.searchsorted(-p[order],-p[order[pos]],side="right")-1
    last=np.searchsorted(pos,ends,side="right")-1
    units=ids[order]
    def score(w):
        wt=w[units[pos]]
        numer=np.cumsum(wt)[last]
        denom=np.cumsum(w[units])[ends]
        return np.dot(wt,numer/np.maximum(denom,1))/max(1,wt.sum())
    assert np.isclose(score(np.ones(ids.max()+1,dtype=int)),ap(y,p))
    return score

def main():
    fixed="h128_lr0.001"
    grid=[f"h{h}_lr{lr}" for h in (64,128,256) for lr in ("0.001","0.003")]
    log=(RES/"logs/exp55_scania_full_gru.log").read_text()
    vals={(int(s),int(k)):float(v) for s,k,v in re.findall(r"scania_full_gru (\d) fold (\d) epochs \d+ val PR-AUC ([\d.]+)",log)}
    assert len(vals)==15
    ds=load_scania(10_000_000,24)
    y,u=ds.y,ds.unit
    del ds
    trucks,ids=np.unique(u,return_inverse=True)
    assert len(trucks)==23550
    table=pd.read_csv(RES/"exp50_scania_fullfull.csv")
    choices=[]; rows=[]; models=[]
    for s in range(3):
        router=np.load(PRED/f"exp50_scania_full_router_CH_s{s}.npz")["p"]
        assert np.isclose(ap(y,router),table.query("seed==@s and method=='router_CH'").PR_AUC.item())
        pred={}; val={}
        for g in grid:
            stem="exp55_scania_full_gru" if g==fixed else f"exp56_scania_gru_{g}"
            with np.load(PRED/f"{stem}_s{s}.npz") as a:
                pred[g]=a["p"]
                val[g]=np.array([vals[s,k] for k in range(5)]) if g==fixed else a["val"]
            assert pred[g].shape==y.shape and np.isfinite(pred[g]).all()
            assert val[g].shape==(5,) and np.isfinite(val[g]).all()
            assert np.isclose(ap(y,pred[g]),pd.read_csv(RES/f"{stem}.csv").query("seed==@s").PR_AUC.item())
        tuned=np.full(len(y),np.nan)
        for k,(_,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(np.zeros(len(y)),y,u)):
            best=max((g for g in grid if g!=fixed),key=lambda g:val[g][k])
            if abs(val[best][k]-val[fixed][k])<=0.00005001:
                raise ValueError(f"Need full precision exp55 validation seed {s} fold {k}")
            pick=max(grid,key=lambda g:val[g][k])
            tuned[te]=pred[pick][te]
            choices.append(dict(seed=s,fold=k,selected=pick,**{g:val[g][k] for g in grid}))
        rows.append(dict(seed=s,router_CH=ap(y,router),tuned=ap(y,tuned),**{g:ap(y,pred[g]) for g in grid}))
        models.append((ranked(y,router,ids),ranked(y,tuned,ids)))
        np.savez_compressed(PRED/f"exp56_tuned_s{s}.npz",p=tuned)
    pd.DataFrame(choices).to_csv(RES/"exp56_validation.csv",index=False)
    df=pd.DataFrame(rows)
    df.to_csv(RES/"exp56_scores.csv",index=False)
    print(df.to_string(),flush=True)
    rng=np.random.default_rng(0)
    diffs=[]
    for i in range(1000):
        w=np.bincount(rng.integers(0,len(trucks),len(trucks)),minlength=len(trucks))
        diffs.append(np.mean([r(w)-g(w) for r,g in models]))
    d=np.asarray(diffs)
    lo,l90,h90,hi=np.quantile(d,[.025,.05,.95,.975])
    g=df.tuned.mean(); r=df.router_CH.mean()
    result=dict(router_CH=r,tuned_GRU=g,diff=r-g,ci95_lo=lo,ci95_hi=hi,
      p=max(.001,2*min(np.mean(d<=0),np.mean(d>=0))),seeds_won=int((df.router_CH>df.tuned).sum()),
      ci90_lo=l90,ci90_hi=h90,fixed_GRU=df[fixed].mean(),
      optimistic_test_selected_setting=df[grid].mean().idxmax(),optimistic_test_selected_AP=df[grid].mean().max())
    for q in (.005,.01,.02):
        result[f"equivalent_{q:.1%}"]=l90 > -q*g and h90 < q*g
    pd.DataFrame([result]).to_csv(RES/"exp56_scania_full_vs_tuned.csv",index=False)
    print(result,flush=True)

if __name__=="__main__":
    main()
