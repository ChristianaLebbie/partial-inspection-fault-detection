"""Fit independent companion-sensor models on the source training split only."""
from exp146 import build,np,pd,r,data,apply_schedule,random_mix,load_cmapss,SimpleNamespace,sys,threadpool_limits
from exp134 import external
from exp131 import Clf
from pathlib import Path

def run(folder):
    folder.mkdir(exist_ok=True)
    cols=load_cmapss('FD001').X.columns
    peers=[c for c in cols if c not in ('m7','m12')]
    source=data(131000).query('part==0').reset_index(drop=True)
    init=source[source.cycle<=40]
    g=init.groupby(init.c1.round().astype(int))[peers]
    ref=g.mean(),g.std()
    X=build(source,ref,peers)
    life=source.rul.to_numpy()
    stable=source.panel.isin([1,3]).to_numpy()
    models=[]
    for mask in [stable,~stable]:
        y=life[mask]
        models.append(Clf(max_iter=140,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=151).fit(
            X[mask],y<=30,sample_weight=np.where((y>=16)&(y<=45),4.,1.)))
    test=external(131000).query('part==2').reset_index(drop=True)
    # A past change in rounded setting rules out the constant-regime specialist.
    stable=test.c1.round().ne(0).groupby(test.engine).cummax().eq(False).to_numpy() & (test.cycle.to_numpy()>=10)
    raw=np.vstack([np.loadtxt(r.parent/f'data/exp64_external/test_FD00{i}.txt') for i in range(1,5)])
    ds=SimpleNamespace(groups=load_cmapss('FD001').groups,y=raw[:,0])
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{i}' for i in range(1,22)])[cols]
    for j in range(15):
        m=apply_schedule(frame,random_mix(ds,150000+j),ds.groups)
        test[cols]=m[cols]
        Z=build(test,ref,peers)
        prob=np.zeros(len(test))
        for mask,h in zip([stable,~stable],models):
            prob[mask]=h.predict_proba(Z[mask])[:,1]
        for target in ['m7','m12']:
            ix=test[target].notna()
            np.savez(folder/f'source_{j}_{target}.npz',engine=test.engine.to_numpy()[ix],cycle=test.cycle.to_numpy()[ix],stable=stable[ix],prob=prob[ix])
        print(j,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        run(Path(sys.argv[1]))

