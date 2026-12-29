"""Experiment 130. No priority. Run from repository root."""
from exp105 import (np,pd,r,load_cmapss,design,LogisticRegression,apply_schedule,random_mix,
                    stable,watch,inputs,make_pipeline,StandardScaler,masked,test_features,
                    ap,threadpool_limits,names)
from sklearn.model_selection import GroupKFold

def regular(p,t,u,h):
    ii,xx=design(p,t,u)
    s=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1))
    s[ii]=h.decision_function(xx)
    return s

def main():
    root=r.parent/'data'
    ds=load_cmapss('FD002')
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        p=z['p']
    idx,train_x=design(p,ds.order,ds.unit)
    history=LogisticRegression(max_iter=1000).fit(train_x,ds.y[idx])
    oof=regular(p,ds.order,ds.unit,history)
    for tr,va in GroupKFold(5).split(train_x,groups=ds.unit[idx]):
        h=LogisticRegression(max_iter=1000).fit(train_x[tr],ds.y[idx[tr]])
        oof[idx[va]]=h.decision_function(train_x[va])
    cut=np.quantile(oof[ds.y==0],.99,method='higher')
    mode=ds.meta['settings'][:,0].round().astype(int)
    obs=apply_schedule(ds.X,random_mix(ds,100),ds.groups)[stable+watch]
    early=ds.order<=40
    stats=obs.loc[early].groupby(mode[early])
    mu,sd=stats.mean(),stats.std()
    train,_=inputs(obs,mode,ds.unit,mu,sd)
    fallback=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train,ds.y)
    ref=pd.read_csv(r/'exp127_masks.csv').set_index(['cohort','seed'])
    frames=[]
    checks=[]
    sensitivity=[]
    for split in ['complete','test']:
        for num in range(1,5):
            name=f'fd00{num}'
            full=split=='complete'
            key=name if full else name+'_test'
            path=root/('cmapss' if full else 'exp64_external')
            raw=np.loadtxt(path/(('train_' if full else 'test_')+name.upper()+'.txt'))
            u=raw[:,0].astype(int)-1
            t=raw[:,1].astype(int)
            n=u.max()+1
            end=np.zeros(n) if full else np.loadtxt(path/f'RUL_{name.upper()}.txt')
            life=(end[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values).astype(int)
            y=(life<=30).astype(int)
            source=full and num==2
            batch=120 if num==2 else 119
            for j in range(3):
                seed=batch*1000+j
                if source:
                    seed=100+j
                    with np.load(r/f'predictions/exp57_fd002_STACK_CHS_s{j}.npz') as z:
                        p=z['p']
                    obs=apply_schedule(ds.X,random_mix(ds,seed),ds.groups)[stable+watch]
                    np.testing.assert_array_equal(ds.meta['rul'],life)
                    np.testing.assert_array_equal(ds.order,t)
                else:
                    i=0 if num==2 else (names+['fd004','fd004_test']).index(key)
                    with np.load(r/f'predictions/exp{batch}_{seed}.npz') as z:
                        ix=z['panel']==i
                        data={k:z[k][ix] for k in z.files}
                    np.testing.assert_array_equal(raw[:,0],data['ids']-1000*i)
                    np.testing.assert_array_equal(t,data['t'])
                    t=data['t']
                    obs=masked(raw,data['g'],ds)
                    _,p=test_features({k:data[k][None,:] for k in 'pchsg'},0,u,t)
                m=raw[:,2].round().astype(int)
                f,flag=inputs(obs,m,u,mu,sd)
                zz=(obs-mu.loc[m].reset_index(drop=True))/sd.loc[m].reset_index(drop=True)
                hit=zz[watch].gt(4)
                active=hit.groupby(u).rolling(12,min_periods=1).max().to_numpy(bool)
                np.testing.assert_array_equal(flag,active.any(1))
                s=regular(p,t,u,history)
                b=np.where(flag,fallback.decision_function(f),s)
                if not source:
                    np.testing.assert_allclose([flag.sum(),ap(y,s),ap(y,b)],ref.loc[(key,seed),['flags','sequential','unshifted']].to_numpy(float),atol=1e-10,rtol=0)
                for q in [.95,.975,.99,.995,0]:
                    th=0. if q==0 else np.quantile(oof[ds.y==0],q,method='higher')
                    before=s>th
                    after=b>th
                    sensitivity.append(dict(split=split,panel=name,seed=seed,q=q,threshold=th,exposed_tp=(flag&before&(y==1)).sum(),
                        rescued=((y==1)&~before&after).sum(),missed=((y==1)&before&~after).sum(),
                        cleared=((y==0)&before&~after).sum(),added=((y==0)&~before&after).sum()))
                a=s>cut
                c=b>cut
                checks.append(dict(split=split,panel=name,seed=seed,threshold=cut,base_ap=ap(y,s),switch_ap=ap(y,b),visits=len(y),switched=flag.sum()))
                frames.append(pd.DataFrame(dict(split=split,panel=name,seed=seed,engine=u,life=life,
                    band=np.digitize(life,[1,16,31,61,101]),visits=1,switched=flag,
                    hit7=hit.m7,hit12=hit.m12,only7=active[:,0]&~active[:,1],only12=active[:,1]&~active[:,0],
                    both=active.all(1),fresh=hit.any(axis=1),observed=obs[watch].notna().any(axis=1),
                    exposed_tp=flag&a&(y==1),exposed_fp=flag&a&(y==0),simultaneous=hit.all(axis=1),positive=y,base_tp=(y==1)&a,switch_tp=(y==1)&c,base_fp=(y==0)&a,switch_fp=(y==0)&c,
                    rescued=(y==1)&~a&c,missed=(y==1)&a&~c,cleared=(y==0)&a&~c,added=(y==0)&~a&c)))
            print(split,name,flush=True)
    pd.DataFrame(checks).to_csv(r/'exp130_masks.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(r/"exp130_sensitivity.csv",index=False)
    report(pd.concat(frames,ignore_index=True))

def report(d):
    keys=['split','panel']
    cols=list(d.columns[6:])
    rng=np.random.default_rng(130)
    for tag,extra in [('stages',['band']),('summary',[]),('continuous',['life'])]:
        g=d.groupby(keys+extra)[cols].sum()
        g['rate']=g.switched/g.visits
        g['net']=g.rescued+g.cleared-g.missed-g.added
        g.to_csv(r/f'exp130_{tag}.csv')
        if tag=='summary':print(g[['rate','rescued','missed','cleared','added','net']])
    onset=[]
    intervals=[]
    engines=[]
    for (split,name),x in d.groupby(keys):
        k=dict(split=split,panel=name)
        first=x[x.switched].groupby(['engine','seed']).life.max()
        ev=x.groupby(['engine','seed'])[['base_tp','switch_tp','positive']].max()
        engines.append(dict(**k,engines=x.engine.nunique(),ever=first.index.get_level_values(0).nunique(),
          engine_masks=len(ev),triggered=len(first),median_first=first.median(),q25=first.quantile(.25),q75=first.quantile(.75),
          eligible=ev.positive.sum(),lost_all=(ev.base_tp&~ev.switch_tp).sum(),gained_any=(~ev.base_tp&ev.switch_tp).sum()))
        for j in range(6):
            onset.append(dict(**k,band=j,first_switch=(np.digitize(first,[1,16,31,61,101])==j).sum()))
        w=rng.multinomial(x.engine.nunique(),np.ones(x.engine.nunique())/x.engine.nunique(),5000)
        for j in [-1,0,1,2,3,4,5]:
            v=x if j==-1 else x[x.band==j]
            if v.empty: continue
            a=v.groupby('engine')[['visits','switched','rescued','missed','cleared','added']].sum().reindex(range(w.shape[1]),fill_value=0)
            total,flags,good,bad,remove,add=(w@a.to_numpy(float)).T
            ok=total>0
            for metric,num in [('rate',flags),('net_per_visit',good+remove-bad-add)]:
                lo,hi=np.quantile(num[ok]/total[ok],[.025,.975])
                intervals.append(dict(**k,band=j,metric=metric,lower=lo,upper=hi))
    for tag,rows in [('engines',engines),('onset',onset),('intervals',intervals)]:
        pd.DataFrame(rows).to_csv(r/f'exp130_{tag}.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
