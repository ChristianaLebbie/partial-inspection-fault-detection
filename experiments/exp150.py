"""150: rebuild frozen confirmation models, then transfer to disjoint engines."""
from exp146 import build,np,pd,r,data,apply_schedule,random_mix,load_cmapss,files,policies,SimpleNamespace,sys,threadpool_limits
from exp131 import Clf

def rebuild():
    raw=np.loadtxt(r.parent/'data/exp96_mirror.txt')
    cols=load_cmapss('FD001').X.columns
    peers=[c for c in cols if c not in ('m7','m12')]
    ds=SimpleNamespace(groups=load_cmapss('FD001').groups,y=raw[:,0])
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{i}' for i in range(1,22)])[cols]
    engines=raw[:,0].astype(int)+200000
    cycles=raw[:,1].astype(int)
    life=pd.Series(engines).groupby(engines).cumcount(ascending=False).to_numpy()
    keys=engines*10000+cycles
    assert np.all(np.diff(keys)>0)
    source=data(131000)
    source=source[(source.part==0)&source.panel.isin([2,4])].reset_index(drop=True)
    init=source[source.cycle<=40]
    g=init.groupby(init.c1.round().astype(int))[peers]
    ref=g.mean(),g.std()
    xs=build(source,ref,peers)
    ys=source.rul.to_numpy().clip(max=100)
    print('extra source engines',source.engine.nunique(),'cycles',len(ys),flush=True)
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    matrices=[]
    for seed in range(131000,131003):
        d=apply_schedule(frame,random_mix(ds,seed+13800),ds.groups)
        d['engine']=engines
        d['cycle']=cycles
        d[['c1','c2','c3']]=raw[:,2:5]
        matrices.append(build(d,ref,peers))
    models=[]
    folds=np.array_split(np.random.default_rng(140).permutation(np.unique(engines)),5)
    for i,test in enumerate(folds):
        cal=folds[(i+1)%5]
        tr=~np.isin(engines,np.r_[test,cal])
        X=np.vstack([m[tr] for m in matrices[:3]]+[xs])
        Y=np.r_[np.tile(life[tr],3),ys]
        model=Clf(max_iter=140,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=147).fit(X,Y<=30,sample_weight=np.where((Y>=16)&(Y<=45),4.,1.))
        models.append(model)
        print('rebuilt',i,flush=True)
    return models,ref,peers

from exp135 import features,Reg
from exp134 import external

def evaluate():
    root=r.parent/'data'
    # Exact ten-cycle prefixes, including settings and all sensors.
    def prefixes(a):
        return {x[:10,1:].tobytes() for x in np.split(a,np.where(np.diff(a[:,0]))[0]+1)}
    seen=prefixes(np.loadtxt(root/'exp96_mirror.txt'))
    for i in range(1,5):
        seen.update(prefixes(np.loadtxt(root/f'cmapss/train_FD00{i}.txt')))
    tests=set()
    for i in range(1,5):
        p=prefixes(np.loadtxt(root/f'exp64_external/test_FD00{i}.txt'))
        assert not p.intersection(seen|tests)
        tests.update(p)
    assert len(tests)==707
    models,ref,confirm_peers=rebuild()
    cache={}
    cuts=pd.read_csv(r/'exp149_followup_thresholds.csv').query("method=='budget006'").groupby('fold').cutoff.max().to_numpy()
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    rows=[]
    base=external(131000).query('part==2').reset_index(drop=True)
    ids=np.unique(base.engine)
    route={u:i for i,g in enumerate(np.array_split(np.random.default_rng(150).permutation(ids),5)) for u in g}
    raw=np.vstack([np.loadtxt(root/f'exp64_external/test_FD00{i}.txt') for i in range(1,5)])
    ds=SimpleNamespace(groups=load_cmapss('FD001').groups,y=raw[:,0])
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{i}' for i in range(1,22)])[load_cmapss('FD001').X.columns]
    assert np.array_equal(raw[:,1],base.cycle)
    for j in range(15):

        seed=131000+j%3
        other=data(seed)
        test=base.copy()
        m=apply_schedule(frame,random_mix(ds,150000+j),ds.groups)
        test[m.columns]=m
        Z=build(test,ref,confirm_peers)
        assert Z.shape[1]==models[0].n_features_in_
        confirmed=np.zeros(len(test),bool)
        for i,h in enumerate(models):
            ix=test.engine.map(route).to_numpy()==i
            confirmed[ix]=h.predict_proba(Z[ix])[:,1]>=cuts[i]
        x=pd.concat([other[other.part!=2],test,other[other.part==2].assign(part=3)],ignore_index=True)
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
            token=(seed,target)
            if token in cache:
                reg,diag,omit,model=cache[token]
            else:
                reg=Reg(max_iter=90,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(X[fit],v[fit])
            pred=reg.predict(X)
            train=d.part.eq(3).to_numpy()
            context=np.column_stack([d.c1,d.c2,d.c3,pred,np.isfinite(X).sum(axis=1),d.groupby('engine').cycle.diff()])
            y=(d.rul.to_numpy()<=30).astype(int)
            if token not in cache:
                diag=Clf(max_iter=75,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(
                 np.column_stack([X[fit],v[fit]]),y[fit])
            def score(ix,val):
                return diag.decision_function(np.column_stack([X[ix],val]))
            alarm=np.quantile(score(cal,v[cal])[y[cal]==0],.99,method='higher')
            cut=np.quantile(abs(v[cal]-pred[cal]),.99,method='higher')

            if token not in cache:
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
                if token in cache and role!=2: continue
                u=d.engine.to_numpy()[sel]
                life=d.rul.to_numpy()[sel]
                stage=np.digitize(-life,[-100,-60,-30,-15])
                clean=v[sel]-pred[sel]
                rng=np.random.default_rng([seed,150,j,7 if target=='m7' else 12] if role==2 else [seed,135,role])
                pulse=rng.random(len(u))<.35
                group=u*10+stage
                pos=pd.Series(group).groupby(group).cumcount().to_numpy()+1
                length=pd.Series(group).groupby(group).transform('size').to_numpy()
                engines,inv=np.unique(u,return_inverse=True)
                inv=inv.ravel()
                if role==2:
                    assert len(engines)==707
                    ok=confirmed[test[target].notna()]
                    alt=omit.decision_function(X[sel])-omit_cut
                    rep=score(sel,pred[sel])-alarm
                    intact=score(sel,v[sel])-alarm
                for kind,shape in [('clean',np.zeros(len(u))),('bias',np.ones(len(u))),('drift',pos/length),('intermittent',pulse.astype(float))]:
                    for mag in ([0] if kind=='clean' else [-1,1,-2,2,-4,4]):
                        if role==1 and mag: break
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
                            cache[token]=(reg,diag,omit,model)
                        if role==1: break
                        raw=score(sel,v[sel]+mag*shape)-alarm
                        risk=model.decision_function(f)
                        partition=d.cycle.to_numpy()[sel]
                        a=np.column_stack([u,partition,life<=30,np.full(len(u),['clean','bias','drift','intermittent'].index(kind)),
                            raw,alt,risk,recent[take][sel],context[sel,-1],abs(e),np.full(len(u),int(target=='m12')),rep,intact])
                        blocks.append(a[use])
            a=np.vstack(blocks)
            keep=a[:,4]>0
            guard=policies(a,lim.loc[seed,target])['agreement3']
            key=u*10000+partition
            assert (np.diff(key)>0).all()
            ix=np.searchsorted(key,a[:,0]*10000+a[:,1])
            assert np.array_equal(life[ix]<=30,a[:,2]>0)
            true=life[ix]<=30
            near=(life[ix]>30)&(life[ix]<=45)
            first=np.zeros(len(ix),bool)
            q=np.flatnonzero(keep&true&(a[:,3]==0))
            first[q[np.unique(a[q,0],return_index=True)[1]]]=True
            panel=(a[:,0].astype(int)-100000)//10000
            for method,out in [('retain',keep),('guard',guard),('confirm_only',keep&ok[ix]),('frozen',(keep&ok[ix])|(guard&~keep))]:
                metrics=pd.DataFrame(dict(n=~true,fp=~true&out,tp=true&out,positive=true,lost=keep&true&~out,
                    first=first,first_lost=first&~out,near=near,near_fp=near&out,
                    recovered=~keep&true&out,added=~keep&~true&out,cleared=keep&~true&~out,
                    intact_lost=keep&true&~out&(a[:,12]>0)))
                rows.append(metrics.groupby([panel,a[:,3].astype(int)]).sum().rename_axis(['panel','kind']).reset_index().assign(j=j,method=method,target=target))
            del a,blocks,metrics
        print('schedule',j,flush=True)
        pd.concat(rows).to_csv(r/'exp150_verified_cells.csv',index=False)
        del other,x,hist,z,X,batches
if __name__=='__main__':
    with threadpool_limits(limits=3, user_api='openmp'), threadpool_limits(limits=1, user_api='blas'):
        evaluate()

