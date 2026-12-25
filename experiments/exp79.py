"""Experiment 79. Primary maximum of current and history under one truck budget."""
from exp75 import DATA,root,GROUP_OF,np,pd,XGBClassifier,rank,upper
from scipy.stats import binomtest
profiles=['random','time_phase']
fleet=pd.read_csv(DATA/'train_tte.csv').set_index('vehicle_id').sort_index()
rng=np.random.default_rng(75001)
n=len(fleet)
split=np.empty(n,int)
split[rng.permutation(n)]=np.repeat([0,1,2],[9420,7065,7065])
repair=fleet.in_study_repair.to_numpy(bool)
end=fleet.length_of_study_time_step.to_numpy()
path=DATA/'train_operational_readouts.csv'
cols=pd.read_csv(path,nrows=0).columns[2:]
groups=[[c for c in cols if c.split('_')[0] in g] for g in GROUP_OF.values()]
assert sorted(sum(groups,[]))==sorted(cols)

def chunks():
    random=np.random.default_rng(75002)
    train_draw=np.random.default_rng(76001)
    carry=None
    last=-1
    def process(x):
        u=fleet.index.get_indexer(x.vehicle_id)
        time=x.time_step.to_numpy()
        assert (np.diff(u)>=0).all() and (np.diff(time)[np.diff(u)==0]>0).all()
        gap=end[u]-time
        hit=repair[u]&(gap>=0)&(gap<=24)
        a=np.empty(len(u),int)
        fit=split[u]==0
        a[fit]=train_draw.integers(3,size=fit.sum())
        a[~fit]=random.integers(3,size=(~fit).sum())
        return x,u,time,hit,[a,np.floor(time).astype(int)%3]
    for part in pd.read_csv(path,chunksize=16000,dtype={c:'float32' for c in cols}):
        x=pd.concat([carry,part],ignore_index=True)
        tail=x.vehicle_id==x.vehicle_id.iloc[-1]
        carry=x[tail].copy()
        result=process(x[~tail].reset_index(drop=True))
        assert result[1][0]>last
        last=result[1][-1]
        yield result
    assert fleet.index.get_loc(carry.vehicle_id.iloc[0])>last
    yield process(carry.reset_index(drop=True))

def design(x,u,time,a):
    raw=x[cols].to_numpy(copy=True)
    mask=np.array([cols.isin(g) for g in groups])[a]
    raw[~mask]=np.nan
    current=np.column_stack([time,a,raw]).astype('float32')
    # Last acquisition of each physical group. No access to intervening channels.
    past=[]
    detail=[]
    for j,g in enumerate(groups):
        idx=np.arange(len(u))
        prev=np.maximum.accumulate(np.where(a==j,idx,-1))
        prev=np.r_[-1,prev[:-1]]
        valid=(prev>=0)&(u[prev]==u)
        age=np.where(valid,time-time[prev],np.nan)
        assert (age[valid]>0).all()
        past.append(age[:,None])
        for v in GROUP_OF[list(GROUP_OF)[j]]:
            now=raw[:,cols.str.startswith(v+'_')]
            old=now[prev].copy()
            old[~valid]=np.nan
            total=old.sum(1)
            detail.append(old/(1+np.abs(total[:,None])))
            delta=now-old
            detail.append(delta/age[:,None])
            past.extend([total[:,None],delta.sum(1)[:,None],
                (np.abs(delta).sum(1)/age)[:,None]])
    return np.column_stack([current,*past,*detail]).astype('float32')

parts=[]
labels=[]
ids=[]
sample=np.random.default_rng(76002)
for x,u,time,hit,choices in chunks():
    for a in choices:
        keep=(split[u]==0)&(hit|(sample.random(len(u))<.06))
        parts.append(design(x,u,time,a)[keep])
        labels.append(hit[keep])
        ids.append(u[keep])
train=np.vstack(parts)
y=np.concatenate(labels)
del parts,labels
print('fit',train.shape,y.sum(),flush=True)

def fit(x,y):
    return XGBClassifier(n_estimators=180,max_depth=5,learning_rate=.06,n_jobs=1,
                        tree_method='hist',random_state=76001).fit(x,y)
width=len(cols)+2
models={'current76':(fit(train[:,:width],y),width)}
# Use the matched current-only model to select the same hard cases for both arms.
hard=[]
hard_ids=[]
control=[]
sample=np.random.default_rng(76002)
choose=np.random.default_rng(77001)
for x,u,time,hit,choices in chunks():
    for a in choices:
        eligible=(split[u]==0)&~repair[u]&(sample.random(len(u))>=.06)
        if not eligible.any(): continue
        X=design(x,u,time,a)[eligible]
        v=u[eligible]
        risk=models['current76'][0].predict_proba(X[:,:width])[:,1]
        start=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]])
        size=np.diff(np.r_[start,len(v)])
        mx=np.maximum.reduceat(risk,start)
        best=np.minimum.reduceat(np.where(risk==np.repeat(mx,size),np.arange(len(v)),len(v)),start)
        alternative=start+choose.integers(size)
        assert np.array_equal(v[best],v[alternative])
        hard.append(X[best])
        hard_ids.append(v[best])
        control.append(X[alternative])
aug=np.vstack([train,*hard])
target=np.r_[y,np.zeros(len(aug)-len(y),bool)]
vehicles=np.concatenate(ids+hard_ids)
assert (split[vehicles]==0).all()

del train,hard,control
models={'reference':[fit(aug,target)]}
for key,w in [('current',width),('history',aug.shape[1])]:
    models[key]=[]
    for seed in [7801,7802,7803,7804]:
        model=XGBClassifier(n_estimators=180,max_depth=5,learning_rate=.06,n_jobs=1,
            tree_method='hist',random_state=seed,colsample_bytree=.65,subsample=.8)
        models[key].append(model.fit(aug[:,:w],target))
        print(key,seed,flush=True)
del aug
scores={name:np.full((n,2,3),-1.) for name in [*models,'max','mean','history75','history90','agreement']}
for x,u,time,hit,choices in chunks():
    idx=split[u]!=0
    for j,a in enumerate(choices):
        X=design(x,u,time,a)[idx]
        pred={}
        for name,ensemble in models.items():
            p=np.mean([m.predict_proba(X[:,:m.n_features_in_])[:,1] for m in ensemble],axis=0)
            pred[name]=p
        c,hist=pred['current'],pred['history']
        pred.update(max=np.maximum(c,hist),mean=(c+hist)/2,history75=.25*c+.75*hist,
                    history90=.1*c+.9*hist,agreement=np.minimum(c,hist))
        for name,p in pred.items():
            assert np.isfinite(p).all()
            for h,keep in enumerate([idx,idx&hit,idx&hit&(time<end[u])]):
                np.maximum.at(scores[name][:,j,h],u[keep],p[keep[idx]])
cal=(split==1)&~repair
neg=(split==2)&~repair
pos=(split==2)&repair
assert np.array_equal(scores['max'],np.maximum(scores['current'],scores['history']))
k=rank(cal.sum(),.01,.05)
rows=[]
flags={}
for name,s in scores.items():
    assert (s[split!=0,:2,0]>=0).all()
    cut=np.sort(s[cal,:,0].max(1))[-1-k]
    for j,scope in enumerate(profiles+['either']):
        alarm=(s[:,j,:] if j<2 else s[:,:2,:].max(1))>cut
        flags[name,scope]=alarm
        fp=sum(alarm[neg,0])
        rows.append(dict(model=name,scope=scope,cutoff=cut,n_cal=cal.sum(),k=k,
            cal_fp=sum(alarm[cal,0]),negatives=sum(neg),fp=fp,upper95=upper(fp,sum(neg)),
            positives=sum(pos),tp=sum(alarm[pos,1]),strictly_before=sum(alarm[pos,2])))
# Diagnostic only. A union of individually calibrated policies lacks joint calibration.
for scope in profiles+['either']:
    alarm=flags['current',scope]|flags['history',scope]
    flags['unadjusted',scope]=alarm
    fp=sum(alarm[neg,0])
    rows.append(dict(model='unadjusted',scope=scope,cutoff=np.nan,n_cal=cal.sum(),k=np.nan,
        cal_fp=sum(alarm[cal,0]),negatives=sum(neg),fp=fp,upper95=upper(fp,sum(neg)),
        positives=sum(pos),tp=sum(alarm[pos,1]),strictly_before=sum(alarm[pos,2])))
out=root/'results'
df=pd.DataFrame(rows)
df.to_csv(out/'exp79_results.csv',index=False)
print(df.to_string(index=False))
pairs=[]
for candidate in ['max','mean','history75','history90','agreement']:
  for ref in ['history','current','reference','unadjusted']:
    for scope in profiles+['either']:
        for metric,subset,index in [('window',pos,1),('early',pos,2),('false',neg,0)]:
            a=flags[candidate,scope][subset,index]
            b=flags[ref,scope][subset,index]
            wins=sum(a&~b)
            losses=sum(b&~a)
            pairs.append(dict(candidate=candidate,reference=ref,scope=scope,metric=metric,candidate_only=wins,
                reference_only=losses,both=sum(a&b),neither=sum(~a&~b),
                p_two_sided=binomtest(wins,wins+losses).pvalue if wins+losses else 1))
pd.DataFrame(pairs).to_csv(out/'exp79_pairs.csv',index=False)
