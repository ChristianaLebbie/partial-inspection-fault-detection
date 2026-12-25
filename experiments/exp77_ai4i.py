"""Retrospective matched Experiment 71 AI4I replay with system-cluster intervals."""
from exp59_fixed import (np,pd,root,sys,load_ai4i,random_mix,apply_schedule,
    hidden_mask,visible_mask,past_features,StratifiedGroupKFold,
    fit_predict,XGB,average_precision_score)
from pfi.schedules import round_robin
from sklearn.ensemble import RandomForestRegressor
rows=[]
parts=[]
def run(schedule,seed):
    d=load_ai4i()
    y,u=d.y,d.unit
    groups=list(d.groups)
    assert groups==['A','B','C']
    sch={'random':random_mix,'rotating':round_robin}[schedule](d,seed+100)
    initial=np.array([groups.index(g) for g in sch])
    x=apply_schedule(d.X,sch,d.groups)
    history=past_features(x,u,d.order)
    def design(view):
        t=view.copy()
        t['power_proxy']=t.rpm*t.torque
        t['thermal_gap']=t.proc-t.air
        t['load_wear']=t.torque*t.wear
        return pd.concat([t,d.static.astype(float)],axis=1)
    first=design(x)
    policy=pd.concat([first,history],axis=1)
    # pair index = excluded group. Train equally on all possible pair views.
    views=[]
    for g in groups:
        keep=set().union(*(d.groups[q] for q in groups if q!=g))
        views.append(design(d.X.where(d.X.columns.isin(keep)[None,:].repeat(len(y),0))))
    cost=np.array([[len(set(d.groups[b])-set(d.groups[a])) for b in groups] for a in groups])
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for k,(tr,te) in enumerate(outer.split(y,y,u)):
        inner=StratifiedGroupKFold(4,shuffle=True,random_state=seed+1)
        a,b=next(inner.split(tr,y[tr],u[tr]))
        train,cal=tr[a],tr[b]
        assert len(set(u[train])|set(u[cal])|set(u[te]))==sum(len(set(u[i])) for i in [train,cal,te])

        r,s=next(inner.split(train,y[train],u[train]))
        evaluate("AI4I",schedule,seed,k,y,initial,cost,first,policy,views,
                 train[r],train[s],cal,te,hidden_mask(d,sch),visible_mask(d,sch),u)

def evaluate(dataset,schedule,seed,k,y,a,cost,first,policy,views,tr,plan,cal,te,h,v,u):
    idx=np.r_[plan,cal,te]
    fit=np.arange(len(idx))<len(plan)
    c=(np.arange(len(idx))<len(plan)+len(cal)) & ~fit
    t=~(fit|c)
    assert len(np.unique(np.r_[tr,idx]))==len(tr)+len(idx)
    params=dict(XGB,n_jobs=1)
    p,_=fit_predict(first.iloc[tr],y[tr],first.iloc[idx],seed,params)
    scores,_=fit_predict(pd.concat([w.iloc[tr] for w in views]),np.tile(y[tr],3),
                         pd.concat([w.iloc[idx] for w in views]),seed,params)
    start=a[idx]
    j=np.arange(len(idx))
    price=cost[start]
    cheap=np.where(price==0,999,price).argmin(1)
    other=3-start-cheap
    arms=np.c_[cheap,other]
    pair=scores.reshape(3,-1).T[j[:,None],3-start[:,None]-arms]
    Y=y[idx].astype(bool)
    # Learn realized incremental threshold crossings using separate planning cases.
    base=fit & ~Y
    eligible=fit & (p<=p[base].max())
    hit=pair>np.quantile(pair[base],.995,axis=0,method='higher')
    utility=hit*np.where(Y,1.,-1.)[:,None]-.01*price[j[:,None],arms]
    choices={'cheapest':(cheap,np.ones(len(idx),bool))}
    for name,features in [('current',first),('history',policy)]:
        z=features.iloc[idx].fillna(-999).copy()
        z['risk_score']=p
        z['group_code']=start
        model=RandomForestRegressor(n_estimators=80,max_depth=6,min_samples_leaf=12,
                                    random_state=seed,n_jobs=1)
        model.fit(z[eligible],utility[eligible])
        pred=model.predict(z)
        chosen=arms[j,pred.argmax(1)]
        go=pred.max(1)>0
        choices[name]=(chosen,go)
        if name=='history':
            choices['same_gate_cheap']=(cheap,go)
            choices['always_route']=(chosen,np.ones(len(idx),bool))
    normal=c & ~Y
    initial=p>p[normal].max()
    budget=int(.008*normal.sum())
    for name,(b,go) in choices.items():
        buy=go & ~initial
        second=pair[j,(b!=cheap).astype(int)]
        healthy=np.sort(second[normal & buy])
        cut=healthy[-budget-1] if len(healthy)>budget else -np.inf
        final=initial | (buy & (second>cut))
        assert not (initial & ~final).any() and (final & normal).sum()<=budget
        def count(mask):
            return int((mask&t).sum())
        row=dict(dataset=dataset,schedule=schedule,seed=seed,fold=k,method=name,
                 faults=count(Y),negative=count(~Y),first_tp=count(initial&Y),
                 first_fp=count(initial&~Y),lost=count(initial&~final),
                 tp=count(final&Y),fp=count(final&~Y),visits=count(buy),
                 switches=count(buy & (b!=cheap)),readings=int(price[j,b][buy&t].sum()))
        for group,mask in [('hidden',h),('visible',v)]:
            if mask is not None:
                m=np.asarray(mask)[idx].astype(bool)
                row[group]=count(m)
                row[group+'_first']=count(m&initial)
                row[group+'_tp']=count(m&final)
        rows.append(row)
        if name in ('history','current'):
            parts.append(pd.DataFrame(dict(schedule=schedule,seed=seed,unit=u[te],method=name,
                positive=Y[t],negative=~Y[t],hidden=h[te],visible=v[te],tp=final[t]&Y[t],
                fp=final[t]&~Y[t],ht=final[t]&h[te],vt=final[t]&v[te],cost=price[j,b][t]*buy[t])))


for schedule in ['random','rotating']:
    for seed in range(5):
        run(schedule,seed)
        print(schedule,seed,flush=True)
base=pd.read_csv(root/'results/exp71_counts.csv').query("dataset=='AI4I'")
key=['schedule','seed','fold','method']
pd.testing.assert_frame_equal(pd.DataFrame(rows).set_index(key).sort_index(),
    base.set_index(key).sort_index(),check_dtype=False,check_like=True)
a=pd.concat(parts).groupby(['schedule','seed','method','unit']).sum()
units=a.index.get_level_values('unit').unique().sort_values()
assert len(units)==120
rng=np.random.default_rng(77003)
w=np.vstack([np.ones(len(units)),rng.multinomial(len(units),np.ones(len(units))/len(units),10000)])
effects={}
for sch in ['random','rotating']:
    for metric,num,den in [('recall_pp','tp','positive'),('hidden_pp','ht','hidden'),
                           ('visible_pp','vt','visible'),('fp_per100','fp','negative'),
                           ('extra_readings_per_visit','cost',None)]:
        differences=[]
        for seed in range(5):
            x=a.loc[(sch,seed,'history')].loc[units]
            z=a.loc[(sch,seed,'current')].loc[units]
            denominator=x[den] if den else x.positive+x.negative
            differences.append((100 if den else 1)*(w@(x[num]-z[num]).values)/(w@denominator.values))
        effects[sch+'_'+metric]=np.mean(differences,axis=0)
d=pd.DataFrame(effects)
sd=d.iloc[1:].std()
assert (sd>0).all() and np.isfinite(d.values).all()
q=((d.iloc[1:]-d.iloc[0])/sd).abs().max(axis=1).quantile(.95)
b=pd.DataFrame(dict(estimate=d.iloc[0],lower=d.iloc[0]-q*sd,upper=d.iloc[0]+q*sd))
b.to_csv(root/'results/exp77_ai4i.csv',index_label='measure')
print(b.round(4))
