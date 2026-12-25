"""SCANIA history under two preassigned partial acquisition schedules."""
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
            delta=now-old
            past.extend([total[:,None],delta.sum(1)[:,None],
                (np.abs(delta).sum(1)/age)[:,None]])
    return np.column_stack([current,*past]).astype('float32')

parts=[]
labels=[]
sample=np.random.default_rng(76002)
for x,u,time,hit,choices in chunks():
    for a in choices:
        keep=(split[u]==0)&(hit|(sample.random(len(u))<.06))
        parts.append(design(x,u,time,a)[keep])
        labels.append(hit[keep])
train=np.vstack(parts)
y=np.concatenate(labels)
del parts,labels
print('fit',train.shape,y.sum(),flush=True)
models={}
for name,width in [('current',len(cols)+2),('history',train.shape[1])]:
    model=XGBClassifier(n_estimators=180,max_depth=5,learning_rate=.06,n_jobs=1,
                        tree_method='hist',random_state=76001)
    models[name]=(model.fit(train[:,:width],y),width)
del train
# Recreate Experiment 75 for paired comparisons.
base=[]
for x,u,time,hit,choices in chunks():
    keep=(split[u]==0)&(rng.random(len(u))<.12)
    base.append(x.loc[keep,cols].copy().assign(target=hit[keep]))
b=pd.concat(base,ignore_index=True)
del base
target=b.pop('target')
old=[XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.07,n_jobs=1,
    tree_method='hist',random_state=75001).fit(b[g],target) for g in groups]
del b
scores={name:np.full((n,3,3),-1.) for name in ['current','history','exp75']}
for x,u,time,hit,choices in chunks():
    idx=split[u]!=0
    z=np.column_stack([m.predict_proba(x[g])[:,1] for m,g in zip(old,groups)])
    for j,a in enumerate(choices):
        X=design(x,u,time,a)
        pred={k:m.predict_proba(X[:,:w])[:,1] for k,(m,w) in models.items()}
        pred['exp75']=z[np.arange(len(u)),a]
        for name,p in pred.items():
            assert np.isfinite(p).all()
            for h,keep in enumerate([idx,idx&hit,idx&hit&(time<end[u])]):
                np.maximum.at(scores[name][:,j,h],u[keep],p[keep])
    np.maximum.at(scores['exp75'][:,2,0],u[idx],z[idx].max(1))
cal=(split==1)&~repair
neg=(split==2)&~repair
pos=(split==2)&repair
k=rank(cal.sum(),.01,.05)
rows=[]
flags={}
scores['matched75']=scores['exp75'][:,:2,:]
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
out=root/'results'
df=pd.DataFrame(rows)
df.to_csv(out/'exp76_results.csv',index=False)
print(df.to_string(index=False))
pairs=[]
for ref in ['exp75','matched75','current']:
    for scope in profiles+['either']:
        for metric,subset,index in [('window',pos,1),('early',pos,2),('false',neg,0)]:
            a=flags['history',scope][subset,index]
            b=flags[ref,scope][subset,index]
            wins=sum(a&~b)
            losses=sum(b&~a)
            pairs.append(dict(reference=ref,scope=scope,metric=metric,history_only=wins,
                reference_only=losses,both=sum(a&b),neither=sum(~a&~b),
                p_two_sided=binomtest(wins,wins+losses).pvalue if wins+losses else 1))
pd.DataFrame(pairs).to_csv(out/'exp76_pairs.csv',index=False)
