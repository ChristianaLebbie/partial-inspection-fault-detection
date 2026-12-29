"""Experiment 136. Generate replay arrays in a temporary directory."""
from exp135 import features,external,data,np,pd,r,Reg,Clf,threadpool_limits
import sys
from pathlib import Path

def build(folder):
    for seed in range(131000,131003):
        other=data(seed)
        x=pd.concat([external(seed),other[other.part==2].assign(part=3)],ignore_index=True)
        cols=[k for k in x if k.startswith('m')]
        mode=x.c1.round().astype(int)
        train=x.part.eq(0)
        g=x.loc[train&(x.cycle<=40),cols].groupby(mode[train&(x.cycle<=40)])
        mu=g.mean().loc[mode].reset_index(drop=True)
        sd=g.std().loc[mode].reset_index(drop=True)
        assert (sd>0).all().all()
        z=(x[cols]-mu)/sd
        hist=z.groupby(x.engine,sort=False).rolling(12,min_periods=1).mean().droplevel(0)
        assert hist.index.equals(z.index)
        for target in ['m7','m12']:
            take=z[target].notna()
            d=x[take].reset_index(drop=True)
            v=z.loc[take,target].to_numpy()
            peers=[c for c in cols if c!=target]
            X=np.column_stack([d[['c1','c2','c3']],z.loc[take,peers],hist.loc[take,peers]])
            fit,cal,tst=[d.part.eq(j).to_numpy() for j in range(3)]
            X=X[:,np.isfinite(X[fit]).any(axis=0)]
            reg=Reg(max_iter=90,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(X[fit],v[fit])
            pred=reg.predict(X)
            train=d.part.eq(3).to_numpy()
            context=np.column_stack([d.c1,d.c2,d.c3,pred,np.isfinite(X).sum(axis=1),d.groupby('engine').cycle.diff()])
            y=(d.rul.to_numpy()<=30).astype(int)
            diag=Clf(max_iter=75,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(
                 np.column_stack([X[fit],v[fit]]),y[fit])
            def score(ix,val):
                return diag.decision_function(np.column_stack([X[ix],val]))
            alarm=np.quantile(score(cal,v[cal])[y[cal]==0],.99,method='higher')
            cut=np.quantile(abs(v[cal]-pred[cal]),.99,method='higher')

            omit=Clf(max_iter=75,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(X[fit],y[fit])
            omit_cut=np.quantile(omit.decision_function(X[cal])[y[cal]==0],.99,method='higher')

            obs=z[peers].notna()
            last=obs.mul(x.cycle,axis=0).where(obs).groupby(x.engine).ffill()
            ages=last.rsub(x.cycle,axis=0).fillna(1000).clip(upper=100)
            recent=ages.le(3).sum(axis=1)
            blocks=[]
            batches=[]
            labels=[]
            for role,sel in enumerate([train,cal,tst]):
                u=d.engine.to_numpy()[sel]
                life=d.rul.to_numpy()[sel]
                stage=np.digitize(-life,[-100,-60,-30,-15])
                clean=v[sel]-pred[sel]
                rng=np.random.default_rng([seed,7 if target=='m7' else 12] if role==2 else [seed,135,role])
                pulse=rng.random(len(u))<.35
                group=u*10+stage
                pos=pd.Series(group).groupby(group).cumcount().to_numpy()+1
                length=pd.Series(group).groupby(group).transform('size').to_numpy()
                engines,inv=np.unique(u,return_inverse=True)
                inv=inv.ravel()
                if role==2:
                    assert len(engines)==707
                for kind,shape in [('clean',np.zeros(len(u))),('bias',np.ones(len(u))),('drift',pos/length),('intermittent',pulse.astype(float))]:
                    for mag in ([0] if kind=='clean' else [-1,1,-2,2,-4,4]):
                        e=clean+mag*shape
                        use=shape!=0 if mag else np.ones(len(u),bool)
                        f,slow=features(e,clean,u,pos,context[sel])
                        if role==0:
                            ix=use if not mag else use&(rng.random(len(u))<.1)
                            batches.append(f[ix])
                            labels.append(np.full(ix.sum(),int(mag!=0)))
                            continue
                        if role==1 and not mag:
                            model=Clf(max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=3,early_stopping=False,random_state=135).fit(np.vstack(batches),np.concatenate(labels))
                        raw=score(sel,v[sel]+mag*shape)-alarm
                        alt=omit.decision_function(X[sel])-omit_cut
                        risk=model.decision_function(f)
                        partition=np.full(len(u),2) if role==2 else np.isin(u,hold).astype(int)
                        a=np.column_stack([u,partition,life<=30,np.full(len(u),['clean','bias','drift','intermittent'].index(kind)),
                            raw,alt,risk,recent[take][sel],context[sel,-1],abs(e),np.full(len(u),int(target=='m12'))])
                        blocks.append(a[use])
            np.save(folder/f'{seed}_{target}.npy',np.vstack(blocks))
            print(seed,target,flush=True)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=False)
    hold=[]
    base=data(131000)
    for panel in range(1,5):
        ids=np.unique(base.engine[(base.panel==panel)&(base.part==1)])
        hold.extend(np.random.default_rng(1360+panel).permutation(ids)[:len(ids)//2])
    with threadpool_limits(limits=1):
        build(folder)

