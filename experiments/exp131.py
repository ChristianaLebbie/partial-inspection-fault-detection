"""Controlled sensor corruption under grouped partial inspection."""
from exp130 import np,pd,r,load_cmapss,random_mix,apply_schedule,threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Clf


stages=['over100','61-100','31-60','16-30','0-15']
def data(seed):
    blocks=[]
    for i in range(1,5):
        d=load_cmapss(f'FD00{i}')
        eng=np.unique(d.unit)
        perm=np.random.default_rng(13100+i).permutation(eng)
        fit,cal,test=np.split(perm,[int(.6*len(eng)),int(.8*len(eng))])
        df=apply_schedule(d.X,random_mix(d,seed+i*10),d.groups).copy()
        df['panel']=i
        df['engine']=d.unit+10000*i
        df['part']=np.select([np.isin(d.unit,fit),np.isin(d.unit,cal)],[0,1],default=2)
        df['rul']=d.meta['rul']
        df['cycle']=d.order
        df[['c1','c2','c3']]=d.meta['settings']
        blocks.append(df)
    x=pd.concat(blocks,ignore_index=True)
    assert x.groupby('engine').part.nunique().max()==1
    assert (x.groupby('engine').cumcount()+1==x.cycle).all()
    return x

def lag(v,u,k):
    return pd.Series(v).groupby(u).shift(k).to_numpy()
def persist(flag,u):
    return flag.astype(int)+np.nan_to_num(lag(flag.astype(float),u,1))+np.nan_to_num(lag(flag.astype(float),u,2))>=2

def main():
    clean,rows,models=[],[],[]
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
            ref=np.quantile(abs(v[cal]),.99,method='higher')
            models.append(dict(seed=seed,target=target,fit=fit.sum(),cal=cal.sum(),test=tst.sum(),
                cut=cut,mode_cut=ref,alarm=alarm))
            u=d.engine.to_numpy()[tst]
            life=d.rul.to_numpy()[tst]
            panel=d.panel.to_numpy()[tst]
            stage=np.digitize(-life,[-100,-60,-30,-15])
            actual=v[tst]
            expected=pred[tst]
            truth=y[tst].astype(bool)
            normal=score(tst,actual)>alarm
            substitute=score(tst,expected)>alarm
            err=actual-expected
            flag=abs(err)>cut
            sustained=persist(flag,u)
            rng=np.random.default_rng([seed,7 if target=='m7' else 12])
            pulse=rng.random(len(u))<.35
            # Each stage is a separate replay with clean prehistory.
            group=u*10+stage
            pos=pd.Series(group).groupby(group).cumcount().to_numpy()+1
            length=pd.Series(group).groupby(group).transform('size').to_numpy()
            masks=[]
            for i in range(1,5):
                for j,label in enumerate(stages):
                    a=(panel==i)&(stage==j)
                    meta=dict(seed=seed,target=target,panel=i,stage=label)
                    masks.append((meta,a))
                    clean.append(dict(**meta,n=a.sum(),alerts=flag[a].sum(),persistent=sustained[a].sum(),
                        mode=(abs(actual[a])>ref).sum(),original=(actual[a]>4).sum(),
                        abs_error=abs(err[a]).sum(),mode_error=abs(actual[a]).sum(),
                        base_tp=(a&truth&normal).sum(),lost=(a&truth&normal&flag&~substitute).sum(),
                        rescued=(a&truth&~normal&flag&substitute).sum(),
                        added=(a&~truth&~normal&flag&substitute).sum(),cleared=(a&~truth&normal&flag&~substitute).sum()))
            for kind,shape in [('bias',np.ones(len(u))),('drift',pos/length),('intermittent',pulse.astype(float))]:
                for magnitude in [1,2,4]:
                    for sign in [-1,1]:
                        delta=sign*magnitude*shape
                        bad=actual+delta
                        hit=abs(bad-expected)>cut
                        # Use unmodified observations before the stage boundary.
                        prev=[]
                        for h in [1,2]:
                            prev.append(np.nan_to_num(lag(hit.astype(float),u,h)))
                            prev[-1]=np.where(pos>h,prev[-1],np.nan_to_num(lag(flag.astype(float),u,h)))
                        persistent=hit.astype(float)+prev[0]+prev[1]>=2
                        before=score(tst,bad)>alarm
                        after=np.where(hit,substitute,before)
                        assert np.array_equal(after[delta==0],np.where(flag,substitute,normal)[delta==0])
                        start=np.flatnonzero(np.r_[True,np.diff(group)!=0])
                        first=np.minimum.reduceat(np.where((delta!=0)&hit,pos,99999),start)
                        onset=np.minimum.reduceat(np.where(delta!=0,pos,99999),start)
                        for meta,a in masks:
                            episodes=a[start]&(onset<99999)
                            found=episodes&(first<99999)
                            q=a&(delta!=0)
                            rows.append(dict(**meta,kind=kind,magnitude=magnitude,sign=sign,n=q.sum(),
                                episodes=episodes.sum(),found=found.sum(),delay=(first[found]-onset[found]).sum(),
                                detected=(q&hit).sum(),persistent=(q&persistent).sum(),
                                mode=(q&(abs(bad)>ref)).sum(),original=(q&(bad>4)).sum(),
                                corrected=(q&(before!=truth)&(after==truth)).sum(),
                                harmed=(q&(before==truth)&(after!=truth)).sum(),
                                rescued=(q&truth&~before&after).sum(),lost=(q&truth&before&~after).sum(),
                                added=(q&~truth&~before&after).sum(),cleared=(q&~truth&before&~after).sum(),
                                baseline_tp=(q&truth&before).sum(),
                                clean_tp=(q&truth&normal).sum(),
                                clean_kept=(q&truth&normal&before).sum(),
                                clean_kept_then_lost=(q&truth&normal&before&~after).sum(),
                                clean_lost_then_recovered=(q&truth&normal&~before&after).sum(),
                                clean_lost_final=(q&truth&normal&~after).sum(),
                                off_alerts=(a&(delta==0)&hit).sum(),off_n=(a&(delta==0)).sum()))
            print(seed,target,len(u),flush=True)
    for key,values in [('clean',clean),('injected',rows),('models',models)]:
        pd.DataFrame(values).to_csv(r/f'exp131_{key}.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
