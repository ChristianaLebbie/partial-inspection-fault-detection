"""Check engine splits, histories, per-seed metrics and matched predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp59_fixed import (np,pd,root,load_cmapss,random_mix,apply_schedule,
    average_precision_score,StratifiedGroupKFold,condition_normalise,past_features,kept_sensors)
name=sys.argv[1]
assert name in ('fd003','fd004')
ds=load_cmapss(name.upper())
u,y=ds.unit,ds.y
for seed in range(5900,5903):
    stem=root/'results'/f'exp59_{name}_seed{seed}'
    table=pd.read_csv(stem.with_suffix('.csv'))
    choices=pd.read_csv(str(stem)+'_choices.csv',keep_default_na=False)
    assert len(choices)==25 and (choices.seed==seed).all()
    with np.load(stem.parent/'predictions'/(stem.name+'.npz')) as z:
        assert np.array_equal(z['unit'],u) and np.array_equal(z['y'],y)
        p,a,fold=z['scores'],z['alarm'],z['fold']
        assert list(z['methods'])==list(table.method)==['current','fixed_history','gated_history','stack_fixed','stack_gated']
    assert p.shape==a.shape==(len(y),5) and a.dtype==bool and ((p>=0)&(p<=1)).all()
    for j in range(5):
        metrics=[average_precision_score(y,p[:,j]),a[y==1,j].mean(),100*a[y==0,j].mean()]
        assert np.allclose(metrics,table.iloc[j,3:].astype(float),atol=1e-10,rtol=0)
    raw=apply_schedule(ds.X,np.asarray(random_mix(ds,100+seed)),ds.groups)
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,u)):
        assert np.array_equal(np.flatnonzero(fold==k),te)
        inner=StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr])
        for part,(fit,test) in enumerate([(tr,te)]+[(tr[i],tr[j]) for i,j in inner]):
            assert not np.intersect1d(u[fit],u[test]).size
            row=choices.iloc[5*k+part]
            assert (row.outer,row.partition)==(k,part)
            assert row.fixed=='|'.join(raw.columns)
            x=condition_normalise(raw,ds.static['cond'].to_numpy(),fit) if name=='fd004' else raw
            h=past_features(x,u,ds.order,stats=('last','stale'))
            assert row.learned=='|'.join(kept_sensors(x,h,y,fit))
    print(name,seed,'different choices',sum(choices.fixed!=choices.learned),'stack score differences',sum(p[:,3]!=p[:,4]),'alarm differences',sum(a[:,3]!=a[:,4]),flush=True)
