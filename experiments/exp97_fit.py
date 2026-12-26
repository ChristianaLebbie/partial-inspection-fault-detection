"""Generate local FD004 test scores without reading test RUL."""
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
path=r/'predictions/exp97_fd004.npz'
if __name__=='__main__':
    ds=load_cmapss('FD004')
    test=np.loadtxt(folder/'test_FD004.txt')
    ids=test[:,0].astype(int)
    t=test[:,1].astype(int)
    tr=np.arange(len(ds.y))
    n=len(tr)+len(ids)
    te=np.arange(len(tr),n)
    unit=np.r_[ds.unit,ids+ds.unit.max()]
    assert not np.intersect1d(unit[tr],unit[te]).size
    y=np.r_[ds.y,np.zeros(len(ids),int)]
    ds.order=np.r_[ds.order,t]
    def keys(mat):
        return pd.DataFrame(dict(a=mat[:,0].round(0)+0.,b=mat[:,1].round(2)+0.,c=mat[:,2].round(0)+0.)).astype(str).agg('|'.join,axis=1)
    lookup=dict(zip(keys(ds.meta['settings']),ds.static.cond))
    cond=np.r_[ds.static.cond,keys(test[:,2:5]).map(lookup)]
    assert np.isfinite(cond).all()
    static=pd.get_dummies(pd.Series(cond.astype(int)).astype(str),prefix='cond',dtype=float)
    tx=pd.DataFrame(test[:,5:],columns=[f'm{i}' for i in range(1,22)])[ds.X.columns]
    # Reuse exact GRU functions without running the Experiment 52 study loop.
    src=Path(__file__).with_name('exp52_confirmatory_router.py').read_text(encoding='utf8')
    exec(src[src.index('class GRUPlus'):src.index('def rX(')])

    # Training data, mask and seed are identical on every pass.
    fit_once=train_seq
    cached=[]
    def train_seq(*args,**kwargs):
        if not cached:
            cached.append(fit_once(*args,**kwargs))
        return cached[0]
    all_scores=[]
    for schedule_seed in [95100,*range(97000,97020)]:
        g=np.random.default_rng(schedule_seed).choice(list(ds.groups),len(ids),p=[1/len(ds.groups)]*len(ds.groups))
        schedule=np.r_[random_mix(ds,100),g]
        X=condition_normalise(apply_schedule(pd.concat([ds.X,tx],ignore_index=True),schedule,ds.groups),cond,tr)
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
        train=logits([np.load(r/'predictions'/f'exp57_fd004_expert_{k}_s0.npz')['p'] for k in 'CHS'])
        mu,sd=train.mean(0),train.std(0)+1e-9
        p=LogisticRegression(C=.5,max_iter=3000).fit((train-mu)/sd,y[tr]).predict_proba((logits([c,h,s])-mu)/sd)[:,1]
        assert len(p)==len(ids) and np.isfinite(p).all()
        if schedule_seed==95100:
            with np.load(r/'predictions/exp95_fd004.npz') as prev:
                print('Replay max difference',np.max(abs(p-prev['p'])),flush=True)
                np.testing.assert_array_equal(g,prev['g'])
        else:
            all_scores.append(dict(p=p,c=c,h=h,s=s,g=g))
        print(schedule_seed,flush=True)
    np.savez_compressed(path,t=t,ids=ids,**{k:np.stack([row[k] for row in all_scores]) for k in 'pchsg'})
