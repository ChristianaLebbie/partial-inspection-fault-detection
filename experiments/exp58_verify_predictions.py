"""Recompute Experiment 58 metrics and outer gate decisions without model fitting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp58_gate import (np,pd,root,load_ai4i,load_cmapss,ai4i_realistic,random_mix,
    apply_schedule,average_precision_score,hidden_mask,visible_mask,StratifiedGroupKFold,
    condition_normalise,past_features,kept_sensors)
for name,count in [('ai4i',10),('fd003',3),('fd004',3)]:
    ds=load_ai4i() if name=='ai4i' else load_cmapss(name.upper())
    y,u=ds.y,ds.unit
    rows=[]
    for seed in range(count):
        stem=root/'results'/f'exp58_{name}_seed{seed}'
        table=pd.read_csv(stem.with_suffix('.csv'))
        with np.load(stem.parent/'predictions'/(stem.name+'.npz')) as z:
            p,a,fold=z['scores'],z['alarm'],z['fold']
            assert np.array_equal(z['unit'],u) and np.array_equal(z['y'],y)
            assert list(z['methods'])==table.method.tolist()
        assert p.shape==a.shape==(len(y),5) and a.dtype==bool and ((0<=p)&(p<=1)).all()
        sch=np.asarray((ai4i_realistic if name=='ai4i' else random_mix)(ds,100+seed))
        raw=apply_schedule(ds.X,sch,ds.groups)
        for j in range(5):
            metrics=[average_precision_score(y,p[:,j]),a[y==1,j].mean(),100*a[y==0,j].mean()]
            if name=='ai4i':
                metrics.extend(a[m(ds,sch),j].mean() for m in (hidden_mask,visible_mask))
            assert np.allclose(metrics,table.iloc[j,3:].astype(float),atol=1e-10,rtol=0)
        splits=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
        for k,(tr,te) in enumerate(splits.split(y,y,u)):
            assert np.array_equal(np.flatnonzero(fold==k),te)
            assert not np.intersect1d(u[tr],u[te]).size
            x=condition_normalise(raw,ds.static['cond'].to_numpy(),tr) if name=='fd004' else raw
            h=past_features(x,u,ds.order,stats=('last','stale'))
            kept=kept_sensors(x,h,y,tr)
            excluded=sorted(set(x.columns)-set(kept))
            rows.append(dict(seed=seed,fold=k,excluded='|'.join(excluded),changed_scores=int((p[te,3]!=p[te,4]).sum()),changed_alarms=int((a[te,3]!=a[te,4]).sum())))
        print(name,seed,table.PR_AUC.iloc[4]-table.PR_AUC.iloc[3],flush=True)
    audit=pd.DataFrame(rows)
    print(audit.groupby('excluded').agg({'fold':'size','changed_scores':'sum','changed_alarms':'sum'}),flush=True)
    audit.to_csv(root/'results'/f'exp58_{name}_gate_checks.csv',index=False)
