"""Experiment 134. Out-of-sample transfer of the Experiment 132 exclusion rule."""
from exp131 import np,pd,r,threadpool_limits,Reg,Clf,data,stages,load_cmapss,apply_schedule,random_mix
from types import SimpleNamespace

def external(seed):
    root=r.parent/'data'
    base=data(seed)
    blocks=[base[base.part<2]]
    seen=set()
    def prefixes(df):
        return [a.iloc[:10,1:].to_numpy(dtype=float).tobytes() for _,a in df.groupby(0)]
    for i in range(1,5):
        seen.update(prefixes(pd.read_csv(root/f'cmapss/train_FD00{i}.txt',sep=r'\s+',header=None)))
    for i in range(1,5):
        raw=pd.read_csv(root/f'exp64_external/test_FD00{i}.txt',sep=r'\s+',header=None)
        end=np.loadtxt(root/f'exp64_external/RUL_FD00{i}.txt')
        ids=np.unique(raw[0])
        assert np.array_equal(ids,np.arange(1,len(end)+1))
        keys=prefixes(raw)
        assert not seen.intersection(keys) and len(set(keys))==len(keys)
        seen.update(keys)
        x=raw.iloc[:,5:].copy()
        x.columns=[f'm{j}' for j in range(1,22)]
        ds=SimpleNamespace(groups=load_cmapss(f'FD00{i}').groups,y=raw[0])
        df=apply_schedule(x[base.filter(regex='^m').columns],random_mix(ds,seed+13400+10*i),ds.groups)
        df['panel']=i
        df['engine']=100000+i*10000+raw[0]
        df['part']=2
        df['rul']=raw.groupby(0)[1].transform('max')-raw[1]+end[raw[0]-1]
        df['cycle']=raw[1]
        df[['c1','c2','c3']]=raw.iloc[:,2:5].values
        blocks.append(df)
    out=pd.concat(blocks,ignore_index=True)
    assert (out.groupby('engine').cumcount()+1==out.cycle).all()
    return out

def build():
    sensors=[]
    audit=[]
    totals=[]
    for seed in range(131000,131003):
        x=external(seed)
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
                alt=omit.decision_function(X[sel])-omit_cut+alarm
                excluded=alt>alarm
                clean=actual-expected
                def combined(e):
                    vals=[e]
                    for h in [1,2,3]:
                        past=np.roll(e,h)
                        past[pos<=h]=np.roll(clean,h)[pos<=h]
                        past[np.roll(u,h)!=u]=np.nan
                        vals.append(past)
                    return abs(np.nanmean(vals,axis=0))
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

                        delta=bad-expected
                        slow=combined(delta)
                        if not test and kind=='clean':
                            reference=np.quantile(np.maximum(abs(delta),2*slow),.99,method='higher')
                            tail=np.quantile(slow,.999,method='higher')
                        if test:
                            for st in range(5):
                                ix=use&(stage==st)
                                fast=abs(delta[ix])>cut
                                joint=fast|(slow[ix]>tail)
                                prior=np.maximum(abs(delta[ix]),2*slow[ix])>reference
                                union=fast|prior
                                assert (joint>=fast).all() and (union>=fast).all() and (union>=prior).all()
                                sensors.append(dict(panel_seed=seed,target=target,kind=kind,mag=mag,stage=stages[st],
                                    n=ix.sum(),instant=fast.sum(),joint=joint.sum(),reference133=prior.sum(),union=union.sum()))
                            for panel in range(1,5):
                                k=use&(u//10000==10+panel)
                                totals.append(dict(panel=panel,kind=kind,n=k.sum(),positive=(truth&k).sum(),
                                    tp=(before&truth&k).sum(),fp=(before&~truth&k).sum()))
                        f=pd.DataFrame(dict(engine=u,test=test,seed=seed,target=target,kind=kind,mag=mag,stage=stage,
                            truth=truth,normal=normal,before=before,sub=sub,excluded=excluded,flag=abs(delta)>cut,
                            f_sensor=int(target=='m12'),f_raw=raw-alarm,f_alt=alt-alarm,
                            f_residual=delta/cut,f_abs=abs(delta)/cut,f_expected=expected,
                            f_cycle=d.cycle.to_numpy()[sel],f_mode=d.c1.to_numpy()[sel],
                            f_setting2=d.c2.to_numpy()[sel],f_setting3=d.c3.to_numpy()[sel]))
                        both=(before!=sub)&use
                        a=f.loc[both].copy()
                        a['cycle']=d.cycle.to_numpy()[sel][both]
                        a['life']=life[both]
                        for j,col in enumerate(availability[sel][both].T):
                            a['age'+str(j)]=col
                        for j,col in enumerate(X[sel][both,3:].T):
                            a['f_peer'+str(j)]=col
                        audit.append(a)

            print(seed,target,flush=True)
    pd.DataFrame(sensors).to_csv(r/'exp134_detector.csv',index=False)
    return pd.concat(audit,ignore_index=True),pd.DataFrame(totals).groupby(['panel','kind']).sum()

def predict(tr,te,age=True):
    cols=[c for c in tr if c.startswith('f_') or (age and c.startswith('age'))]
    model=Clf(max_iter=65,max_leaf_nodes=7,min_samples_leaf=80,l2_regularization=5,
                  early_stopping=False,random_state=132).fit(tr[cols],tr['sub']==tr.truth)
    return model.predict_proba(te[cols])[:,1]


def run():
    a,b=build()
    t=a[a.test==1].copy()
    t['panel']=t.engine//10000-10
    p=predict(a[a.test==0],t)
    learned=np.where(p>np.where(t.before,.8,.5),t['sub'],t.before)
    rows=[]
    for name,out in [('original',t.before),('learned',learned),('guard',t.before|learned),('either',t.before|t['sub'])]:
        gain=out&~t.before
        drop=~out&t.before
        z=t.assign(rescued=gain&t.truth,added=gain&~t.truth,lost=drop&t.truth,
                   protected=drop&t.truth&t.normal,cleared=drop&~t.truth)
        v=b.join(z.groupby(['panel','kind'])[['rescued','added','lost','protected','cleared']].sum()).fillna(0)
        v['method']=name
        v['net']=v.rescued+v.cleared-v.lost-v.added
        rows.append(v)
        if name=='learned':
            q=z[z.lost & z.kind.ne('clean')]
            print('lost engine, cycle pairs',len(q[['engine','cycle']].drop_duplicates()),'engines',q.engine.nunique())
    pd.concat(rows).reset_index().to_csv(r/'exp134_policy.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

