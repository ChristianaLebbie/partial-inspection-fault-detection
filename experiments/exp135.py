"""Experiment 135. Conditional residual history under a shared false-flag budget."""
from exp134 import external,data,np,pd,r,Reg,Clf,threadpool_limits

def features(e,clean,u,pos,context):
    lags=[e]
    for j in range(1,16):
        prev=np.roll(e,j)
        prev[pos<=j]=np.roll(clean,j)[pos<=j]
        prev[np.roll(u,j)!=u]=np.nan
        lags.append(prev)
    a=np.array(lags)
    features=[abs(e),abs(e-a[1]),abs(e-a[2])]
    for n in (2,4,8,16):
        w=a[:n]
        m=np.nanmean(w,axis=0)
        features.extend([abs(m),np.nanstd(w,axis=0),abs(e-m),np.nanmean(abs(w),axis=0)])
    return np.column_stack([*features,context]),abs(np.nanmean(a[:4],axis=0))

def run():
    rows=[]
    per=[]
    cuts=[]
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
                    if role==1 and kind!='clean': continue
                    for mag in ([0] if kind=='clean' else [-1,1,-2,2,-4,4]):
                        e=clean+mag*shape
                        use=shape!=0 if mag else np.ones(len(u),bool)
                        f,slow=features(e,clean,u,pos,context[sel])
                        if role==0:
                            ix=use if not mag else use&(rng.random(len(u))<.1)
                            batches.append(f[ix])
                            labels.append(np.full(ix.sum(),int(mag!=0)))
                            continue
                        if role==1:
                            model=Clf(max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=3,early_stopping=False,random_state=135).fit(np.vstack(batches),np.concatenate(labels))
                        ref=np.maximum(abs(e),2*slow)
                        if role==1:
                            q1,q2=[np.quantile(z,.99,method='higher') for z in (abs(e),ref)]
                        union=np.maximum(abs(e)/q1,ref/q2)
                        scores=dict(instant=abs(e),history4=ref,union=union,learned=model.decision_function(f),legacy=union)
                        if role==1:
                            thresholds={k:np.quantile(z,.99,method='higher') if k!='legacy' else 1 for k,z in scores.items()}
                            continue
                        if not mag:
                            exact={k:np.sort(z)[-int(len(z)*.01)-1] for k,z in scores.items()}
                        for setting,limits in [('calibration',thresholds),('roc',exact)]:
                            for k,score in scores.items():
                                if setting=='roc' and k=='legacy': continue
                                hit=use&(score>limits[k])
                                rows.append([seed,target,kind,abs(mag),setting,k,use.sum(),hit.sum()])
                                if abs(mag)==2 and kind in ('drift','intermittent') and k!='legacy':
                                    per.append([setting,kind,k,np.bincount(inv,weights=hit,minlength=707)])
                        if not mag:
                            cuts.extend([[seed,target,k,t] for k,t in thresholds.items()])
            print(seed,target,flush=True)
    out=pd.DataFrame(rows,columns=['seed','target','kind','sd','setting','method','n','hit']).groupby(['seed','target','kind','sd','setting','method']).sum().reset_index()
    out.to_csv(r/'exp135_rates.csv',index=False)
    pd.DataFrame(cuts,columns=['seed','target','method','threshold']).to_csv(r/'exp135_thresholds.csv',index=False)
    rng=np.random.default_rng(135)
    w=np.hstack([rng.multinomial(n,np.ones(n)/n,5000) for n in [100,259,100,248]])
    results=[]
    for setting in ['calibration','roc']:
        for kind in ['drift','intermittent']:
            def count(name):
                return sum(v for a,b,c,v in per if (a,b,c)==(setting,kind,name))
            for ctrl in ['instant','history4','union']:
                delta=count('learned')-count(ctrl)
                results.append([setting,kind,ctrl,delta.sum(),*np.percentile(w@delta,[2.5,97.5])])
    pd.DataFrame(results,columns=['setting','kind','control','difference','lo','hi']).to_csv(r/'exp135_pairs.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

