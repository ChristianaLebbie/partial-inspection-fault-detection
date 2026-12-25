"""Experiment 72. Bound the cheap follow-up before ordering any measurement."""
import json
from scipy.special import expit, logit
def upper(model,first):
    # Missing here means either unavailable or unobserved. Both branches
    # are possible. No follow-up values are used to tighten the bound.
    booster=model.get_booster()
    config=json.loads(booster.save_config())['learner']['learner_model_param']
    intercept=logit(float(config['base_score'].strip('[]')))
    X={k:first[k].to_numpy(dtype=np.float32) for k in first}
    def visit(node):
        if 'leaf' in node:
            return node['leaf']
        branch={c['nodeid']:visit(c) for c in node['children']}
        l,r=branch[node['yes']],branch[node['no']]
        x=X[node['split']]
        return np.where(np.isnan(x),np.maximum(l,r),
                        np.where(x<np.float32(node['split_condition']),l,r))
    trees=booster.get_dump(dump_format='json')
    return expit(intercept+sum(visit(json.loads(tree)) for tree in trees)+.001)
from exp59_fixed import (np,pd,root,sys,load_ai4i,random_mix,apply_schedule,
    hidden_mask,visible_mask,past_features,StratifiedGroupKFold,
    fit_predict,XGB,average_precision_score)
from pfi.schedules import round_robin
from sklearn.ensemble import RandomForestRegressor
rows=[]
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
                 train[r],train[s],cal,te,hidden_mask(d,sch),visible_mask(d,sch))

def evaluate(dataset,schedule,seed,k,y,a,cost,first,policy,views,tr,plan,cal,te,h=None,v=None):
    idx=np.r_[plan,cal,te]
    fit=np.arange(len(idx))<len(plan)
    c=(np.arange(len(idx))<len(plan)+len(cal)) & ~fit
    t=~(fit|c)
    assert len(np.unique(np.r_[tr,idx]))==len(tr)+len(idx)
    params=dict(XGB,n_jobs=1)
    p,_=fit_predict(first.iloc[tr],y[tr],first.iloc[idx],seed,params)
    scores,model2=fit_predict(pd.concat([w.iloc[tr] for w in views]),np.tile(y[tr],3),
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
    bound=upper(model2,first.iloc[idx])
    assert (bound[:,None]>=pair-1e-7).all()
    cheap_healthy=np.sort(pair[normal & ~initial,0])
    cutoff=cheap_healthy[-budget-1] if len(cheap_healthy)>budget else -np.inf
    skip=(bound<=cutoff) & ~initial
    baseline=initial | (pair[:,0]>cutoff)
    assert not (skip & baseline).any()
    choices['bounded']=(cheap,~skip)
    hb,hgo=choices['history']
    extra=skip & hgo & (hb!=cheap)
    choices['rescue']=(np.where(extra,hb,cheap),~skip | extra)
    for name,(b,go) in choices.items():
        buy=go & ~initial
        second=pair[j,(b!=cheap).astype(int)]
        healthy=np.sort(second[normal & buy])
        cut=healthy[-budget-1] if len(healthy)>budget else -np.inf
        final=initial | (buy & (second>cut))
        if name in ('bounded','rescue'):
            final=initial | (~skip & buy & (second>cutoff))
            assert np.array_equal(final,baseline)
            if name=='rescue':
                left=int(.01*normal.sum())-int((normal & final).sum())
                neg=np.sort(second[normal & extra])
                limit=neg[-left-1] if len(neg)>left else 1.
                final |= extra & (second>limit)
        assert not (initial & ~final).any()
        assert (final & normal).sum()<=(int(.01*normal.sum()) if name=='rescue' else budget)
        def count(mask):
            return int((mask&t).sum())
        row=dict(dataset=dataset,schedule=schedule,seed=seed,fold=k,method=name,
                 lost_cheap=count(baseline & ~final),certified=count(skip),cutoff=cutoff,max_pair=pair[t,0].max(),faults=count(Y),negative=count(~Y),first_tp=count(initial&Y),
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

"""Exploratory single-rig transfer check. Supply the original UCI 447 ZIP."""
import hashlib
import sys
import zipfile
from pathlib import Path
path = Path(sys.argv[1])
with path.open('rb') as f:
    assert hashlib.file_digest(f, 'sha256').hexdigest() == '24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'
pressure='--pressure' in sys.argv
groups = {0:['PS1','FS1'], 1:['PS1','EPS1','VS1'], 2:['FS1','VS1','TS1']}
if pressure:
    for g in groups:
        groups[g].append(['PS2','PS3','PS2'][g])
cost = np.array([[len(set(b)-set(a)) for b in groups.values()] for a in groups.values()])
with zipfile.ZipFile(path) as z:
    profile = np.loadtxt(z.open('profile.txt'))
    def features(s):
        with z.open(s+'.txt') as f:
            for line in f:
                x=np.fromstring(line,sep=' ').reshape(60,-1)
                yield np.r_[x.mean(),x.min(),x.max(),x.std(),x.mean(1),x.std(1)]
    def means(s):
        with z.open(s+'.txt') as f:
            return [np.fromstring(line, sep=' ').mean() for line in f]
    raw = pd.DataFrame({s:means(s) for s in sorted(set(sum(groups.values(),[])))})

    rich=pd.concat([pd.DataFrame(list(features(s))).add_prefix(s+'_') for s in raw],axis=1)
i = np.arange(len(profile))
block = i//21




seed = 70001

for variant,data in ([('pressure',rich)] if pressure else [('mean',raw),('wave',rich)]):
 for schedule in ['random','rotation']:
    a = (np.random.default_rng(seed).integers(3,size=len(i)) if schedule=='random'
         else (i+np.random.default_rng(70002).integers(3))%3)
    masks = np.array([[s.split('_')[0] in g for s in data] for g in groups.values()])
    x = data.where(masks[a])
    history = x.groupby(block).ffill().groupby(block).shift().add_prefix('last_')
    first = x
    views = [data.where(np.tile(masks[j-1]|masks[j-2],(len(i),1)))
             for j in range(3)]

    for name,col,ok in [('pump',2,0),('valve',1,100),('accumulator',3,130)]:
        evaluate(name+'_'+variant,schedule,seed,0,(profile[:,col]!=ok).astype(int),a,cost,first,
                 pd.concat([first,history],axis=1),views,i[:882],i[882:1323],i[1323:1764],i[1764:])
if pressure:
    result=pd.DataFrame(rows)
    assert len(result)==42
    result.to_csv(root/'results/exp72_pressure.csv',index=False)
    print(result[result.method.isin(['bounded','cheapest'])][['dataset','schedule','method','tp','fp','readings']])
    sys.exit()
for sch in ['random','rotating']:
    for replication in range(5):
        run(sch,replication)
        print(sch,replication,flush=True)
out=pd.DataFrame(rows)
assert len(out)==434
out.to_csv(root/'results/exp72_counts.csv',index=False)
summary=out.drop(columns=['fold','cutoff','max_pair']).groupby(['dataset','schedule','method','seed']).sum(min_count=1)
summary=summary.groupby(level=[0,1,2]).mean()
summary['yield1000']=1000*(summary.tp-summary.first_tp)/summary.readings.replace(0,np.nan)
summary['fa100']=100*summary.fp/summary.negative
summary.to_csv(root/'results/exp72_summary.csv')
print(summary[['tp','fp','readings','yield1000']].round(2))
