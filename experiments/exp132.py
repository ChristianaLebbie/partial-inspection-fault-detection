"""Learn whether replacing a target improves a binary diagnosis."""
from exp131 import np,pd,r,threadpool_limits,Reg,Clf,data,stages
from scipy.special import expit
def build():
    records=[]
    counts=[]
    for seed in range(131000,131003):
        x=data(seed)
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
            y=(d.rul.to_numpy()<=30).astype(int)
            reg=Reg(max_iter=90,max_leaf_nodes=15,early_stopping=False,random_state=131).fit(X[fit],v[fit])
            pred=reg.predict(X)
            # Frozen diagnostic, used only to audit replacement of a flagged reading.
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
            availability=np.column_stack([obs.sum(axis=1)[take],recent[take],ages.mean(axis=1)[take],
                                           ages.max(axis=1)[take],ages.loc[take]])
            for test,sel in enumerate([cal,tst]):
                u=d.engine.to_numpy()[sel]
                life=d.rul.to_numpy()[sel]
                stage=np.digitize(-life,[-100,-60,-30,-15])
                actual=v[sel]
                expected=pred[sel]
                truth=y[sel].astype(bool)
                normal=score(sel,actual)>alarm
                alt=score(sel,expected)
                excluded=omit.decision_function(X[sel])>omit_cut
                rng=np.random.default_rng([seed,7 if target=='m7' else 12] if test else [seed,131,12 if target=='m12' else 7])
                pulse=rng.random(len(u))<.35
                group=u*10+stage
                pos=pd.Series(group).groupby(group).cumcount().to_numpy()+1
                length=pd.Series(group).groupby(group).transform('size').to_numpy()
                for kind,shape in [('clean',np.zeros(len(u))),('bias',np.ones(len(u))),('drift',pos/length),('intermittent',pulse.astype(float))]:
                    for mag in ([0] if kind=='clean' else [-1,1,-2,2,-4,4]):
                        bad=actual+mag*shape
                        use=(shape!=0) if mag else np.ones(len(u),bool)
                        raw=score(sel,bad)
                        before=raw>alarm
                        sub=alt>alarm
                        if not test: use &= before!=sub
                        delta=bad-expected
                        f=pd.DataFrame(dict(engine=u,test=test,seed=seed,target=target,kind=kind,mag=mag,stage=stage,
                            truth=truth,normal=normal,before=before,sub=sub,excluded=excluded,flag=abs(delta)>cut,
                            equal=(.5*expit(raw)+.5*expit(alt)>expit(alarm)),
                            fixed=(.9*expit(raw)+.1*expit(alt)>expit(alarm)),
                            f_sensor=int(target=='m12'),f_raw=raw-alarm,f_alt=alt-alarm,
                            f_residual=delta/cut,f_abs=abs(delta)/cut,f_expected=expected,
                            f_cycle=d.cycle.to_numpy()[sel],f_mode=d.c1.to_numpy()[sel],
                            f_setting2=d.c2.to_numpy()[sel],f_setting3=d.c3.to_numpy()[sel]))
                        if test:
                            totals=f.loc[use,['engine','kind','truth','before','normal','stage','seed','target','mag']].copy()
                            totals['tp']=totals.truth&totals.before
                            totals['fp']=~totals.truth&totals.before
                            totals['kept']=totals.tp&totals.normal
                            totals['n']=1
                            totals['panel']=totals.engine//10000
                            counts.append(totals.groupby(['kind','panel','stage','seed','target','mag'])[['n','truth','tp','fp','kept']].sum())
                        use &= (before!=sub)|(before!=excluded)
                        a=f.loc[use].copy()
                        for j,col in enumerate(availability[sel][use].T):
                            a['age'+str(j)]=col
                        for j,col in enumerate(X[sel][use,3:].T):
                            a['f_peer'+str(j)]=col
                        records.append(a)
            print(seed,target,flush=True)
    counts=pd.concat(counts).reset_index()
    counts.to_csv(r/'exp132_counts.csv',index=False)
    return pd.concat(records,ignore_index=True)

def run():
    frame=build()
    train=frame[frame.test==0]
    test=frame[frame.test==1].copy()
    assert not set(train.engine)&set(test.engine)
    test['panel']=test.engine//10000
    assert (train.before!=train['sub']).all()
    diff=test.before!=test['sub']
    for label,age in [('learned',True),('without_age',False)]:
        cols=[c for c in frame if c.startswith('f_') or (age and c.startswith('age'))]
        model=Clf(max_iter=65,max_leaf_nodes=7,min_samples_leaf=80,l2_regularization=5,
                  early_stopping=False,random_state=132).fit(train[cols],train['sub']==train.truth)
        p=model.predict_proba(test[cols])[:,1]
        test[label]=diff&(p>np.where(test.before,.8,.5))
        if age:
            test['symmetric']=diff&(p>.5)
            test['restricted']=test.learned&test.flag
    print(len(train),len(test),flush=True)
    evaluate(test)

def evaluate(t):
    methods=dict(regular=t.before,automatic=np.where(t.flag,t['sub'],t.before),
                 exclusion=np.where(t.flag,t.excluded,t.before),equal=t.equal,fixed=t.fixed,
                 either=t.before|t["sub"],always=t["sub"])
    for k in ['learned','without_age','restricted','symmetric']:
        methods[k]=np.where(t[k],t['sub'],t.before)
    out=[]
    boot=[]

    for k,after in methods.items():
        g=t[['seed','engine','target','panel','kind','stage','mag']].copy()
        g['policy']=k
        g['rescued']=t.truth&~t.before&after
        g['lost']=t.truth&t.before&~after
        g['added']=~t.truth&~t.before&after
        g['cleared']=~t.truth&t.before&~after
        g['protected_loss']=g.lost&t.normal
        g['restored']=g.rescued&t.normal
        g['corrected']=g.rescued.astype(int)+g.cleared
        g['harmed']=g.lost.astype(int)+g.added
        g['net']=g.corrected-g.harmed
        metrics=list(g.columns[8:])
        out.append(g.groupby(['policy','seed','panel','target','kind','stage','mag'])[metrics].sum())
        boot.append(g[g.kind!='clean'].groupby(['policy','engine'])[metrics].sum())
    res=pd.concat(out).reset_index()
    res.to_csv(r/'exp132_changes.csv',index=False)
    res['sample']=np.where(res.kind=='clean','clean','injected')
    summary=res.groupby(['sample','policy'])[metrics].sum()
    print(summary.to_string())
    summary.to_csv(r/'exp132_summary.csv')
    # Stratified bootstrap includes engines with no discordant decisions.
    engines=[]
    rng=np.random.default_rng(132)
    weights=[]
    src=data(131000)
    for i in range(1,5):
        ids=src[(src.panel==i)&(src.part==2)].engine.unique()
        engines.extend(ids)
        weights.append(rng.multinomial(len(ids),np.ones(len(ids))/len(ids),5000))
    assert len(engines)==142
    w=np.hstack(weights)
    b=pd.concat(boot)
    intervals=[]
    for k in methods:
        if k=='learned': continue
        delta=b.loc['learned'].reindex(engines,fill_value=0)-b.loc[k].reindex(engines,fill_value=0)
        draws=w@delta.to_numpy(float)
        for j,m in enumerate(metrics):
            low,hi=np.percentile(draws[:,j],[2.5,97.5])
            intervals.append(dict(control=k,metric=m,gain=delta[m].sum(),lower=low,upper=hi))
    pd.DataFrame(intervals).to_csv(r/'exp132_intervals.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
