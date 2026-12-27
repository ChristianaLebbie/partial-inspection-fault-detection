"""Generate local matched FD003 scores without reading test RUL."""
from pathlib import Path
from exp93 import np,pd,r,load_cmapss,random_mix,LogisticRegression
from pfi.schedules import apply_schedule
from pfi.methods import condition_normalise,_cols
from pfi.history import past_features
from pfi.strong import kept_sensors
from pfi.evaluate import fit_predict,XGB
from pfi.grud import make_sequences,_sub
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn

torch.set_num_threads(2)
root=r.parent
folder=root/'data/exp64_external'
path=r/'predictions/exp100_matched.npz'
if __name__=='__main__':
    ds=load_cmapss('FD003')
    test=np.loadtxt(folder/'test_FD003.txt')
    ids=test[:,0].astype(int)
    t=test[:,1].astype(int)
    tr=np.arange(len(ds.y))
    n=len(tr)+len(ids)
    te=np.arange(len(tr),n)
    unit=np.r_[ds.unit,ids+ds.unit.max()]
    assert not np.intersect1d(unit[tr],unit[te]).size
    y=np.r_[ds.y,np.zeros(len(ids),int)]
    ds.order=np.r_[ds.order,t]
    static=pd.DataFrame({'cond_0':np.ones(n)})
    tx=pd.DataFrame(test[:,5:],columns=[f'm{i}' for i in range(1,22)])[ds.X.columns]
    with np.load(r/'predictions/exp100_transfer.npz') as z:
        mask=z['panel']==2
        g=z['g'][mask]
        np.testing.assert_array_equal(z['ids'][mask],ids+2000)
        np.testing.assert_array_equal(z['t'][mask],t)
    schedule=np.r_[random_mix(ds,100),g]
    X=apply_schedule(pd.concat([ds.X,tx],ignore_index=True),schedule,ds.groups)
    # Reuse exact GRU functions without running the Experiment 52 study loop.
    src=Path(__file__).with_name('exp52_confirmatory_router.py').read_text(encoding='utf8')
    exec(src[src.index('class GRUPlus'):src.index('def rX(')])
    print('Fitting GRU',flush=True)
    s=seq_fit_predict(dict(hidden=128,lr=1e-3),X,tr,te,0)
    H=past_features(X,unit,ds.order,stats=('last','stale'))
    keep=kept_sensors(X,H,y,tr)
    def predict(parts):
        f=pd.concat(parts,axis=1)
        return fit_predict(f.iloc[tr],y[tr],f.iloc[te],0,dict(XGB,n_jobs=2))[0]
    c=predict([X,static])
    h=predict([X,_cols(H,'last',keep),static])
    def logits(ps):
        z=np.clip(np.column_stack(ps),1e-6,1-1e-6)
        return np.log(z/(1-z))
    train=logits([np.load(r/'predictions'/f'exp57_fd003_expert_{k}_s0.npz')['p'] for k in 'CHS'])
    mu,sd=train.mean(0),train.std(0)+1e-9
    p=LogisticRegression(C=.5,max_iter=3000).fit((train-mu)/sd,y[tr]).predict_proba((logits([c,h,s])-mu)/sd)[:,1]
    assert len(p)==len(ids) and np.isfinite(p).all()
    np.savez_compressed(path,p=p,c=c,h=h,s=s,g=g,t=t,ids=ids)
    print('Frozen',len(p),flush=True)
