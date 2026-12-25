"""Run with the UCI 447 and 138 ZIP paths, Python 3.11."""
from pathlib import Path
import hashlib,sys,zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score

out=Path(__file__).resolve().parents[1]/'results'
def source(path,digest):
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    return zipfile.ZipFile(path)

def signal(x):
    # Every ten-second load step. Preserve local shape, ripple and relative change.
    windows=x.reshape(6,-1)
    d=np.diff(windows,axis=1)
    anchor=windows[:,-100:].mean(1,keepdims=True)
    transient=windows[:,:100]-anchor
    freq=abs(np.fft.rfft(windows-windows.mean(1,keepdims=True)))
    return np.concatenate([transient.reshape(6,20,5).mean(2).ravel(),
        np.percentile(d,[1,5,95,99],axis=1).ravel(),d.std(1),d.min(1),d.max(1),
        windows.std(1),np.diff(anchor[:,0]),np.ptp(windows,axis=1),
        np.stack([np.linalg.norm(b,axis=1) for b in np.array_split(freq[:,1:],10,axis=1)]).ravel()])

rows=[]
def evaluate(site,mode,x,y,tr,cal,te,level):
    assert len(set(tr)|set(cal)|set(te))==len(tr)+len(cal)+len(te)
    assert all(len(np.unique(y[z]))==2 for z in [tr,cal,te])
    scores=[]
    for a in x:
        model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,max_features='sqrt',
                                   random_state=73001,n_jobs=1,class_weight='balanced')
        model.fit(a[tr],y[tr])
        scores.append(np.rint(model.predict_proba(a)[:,1]*1000).astype(int))
    scores=np.stack(scores,axis=1)
    assert scores.shape==(len(y),3) and scores.min()>=0 and scores.max()<=1000
    normal=cal[y[cal]==0]
    def threshold(s):
        return np.sort(s[normal])[-1-int(.008*len(normal))]
    def add(name,s,alarm,cost,reference):
        yes=y[te]==1
        p=alarm[te]
        row=dict(dataset=site,features=mode,policy=name,cal_neg=len(normal),cut=threshold(s),
                 positives=yes.sum(),negatives=(~yes).sum(),tp=sum(p&yes),fp=sum(p&~yes),
                 ap=average_precision_score(yes,s[te]),channels=cost[te].sum(),
                 changed=sum(p!=reference[te]),lost=sum(~p&reference[te]))
        for k in [90,100,115]:
            l=level[te]==k
            row['n'+str(k)]=l.sum()
            row['tp'+str(k)]=(l&p).sum()
        rows.append(row)
    s=scores.sum(1)
    cut=threshold(s)
    ref=s>cut
    for n in [1,2,3]:
        z=scores[:,:n].sum(1)
        add('fixed'+str(n),z,z>threshold(z),np.full(len(y),n),ref)
    # Only buy when a remaining score could change the strict decision.
    for j in range(3):
        partial=np.zeros(len(y),int)
        cost=np.zeros(len(y),int)
        for i in range(3):
            need=(partial<=cut)&(partial+1000*(3-i)>cut)
            partial[need]+=scores[need,(i+j)%3]
            cost+=need
        assert np.array_equal(partial>cut,ref)
        add('safe'+str(j),s,partial>cut,cost,ref)

with source(sys.argv[1],'24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2') as z:
    profile=np.loadtxt(z.open('profile.txt'))
    level=profile[:,3]
    y=(level<130).astype(int)
    rich,means,ramp=[],[],[]
    for sensor in ['PS1','PS2','EPS1']:
        with z.open(sensor+'.txt') as f:
            x=np.stack([np.fromstring(line,sep=' ') for line in f])
        assert x.shape==(2205,6000)
        rich.append(np.stack([signal(r) for r in x]))
        means.append(x.mean(1,keepdims=True))
        ramp.append(np.c_[x[:,:100]-x[:,0,None],np.diff(x[:,:100],axis=1)])
        del x
    ix=np.arange(len(y))
    for name,x in [('mean',means),('transient',rich),('ramp',ramp)]:
        evaluate('accumulator',name,x,y,ix[:1323],ix[1323:1764],ix[1764:],level)
    # Secondary diagnostic. Hold out entire valve settings, never random cycles.
    valve=profile[:,1]
    for k,v in enumerate(np.unique(valve)):
        c=np.unique(valve)[(k+1)%4]
        train=ix[(valve!=v)&(valve!=c)]
        for name,x in [('transient',rich),('ramp',ramp)]:
            evaluate('valveout'+str(int(v)),name,x,y,train,ix[valve==c],ix[valve==v],level)
with source(sys.argv[2],'cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e') as z:
    records=[]
    for k in range(1,6):
        lines=iter(l.strip() for l in z.read(f'lp{k}.data').decode().splitlines() if l.strip())
        for label in lines:
            x=np.array([list(map(int,next(lines).split())) for _ in range(15)])
            assert x.shape==(15,6)
            records.append((k,int(label not in ('normal','ok')),x))
    assert len(records)==463
    task,y,x=map(np.array,zip(*records))
    x=x.astype(float)
    features=[]
    for axis in range(3):
        a=x[:,:,[axis,axis+3]]
        features.append(np.hstack([a.mean(1),a.std(1),a.min(1),a.max(1),np.diff(a,axis=1).std(1)]))
    # LP3 duplicates LP2. LP5 overlaps LP2 and LP4. Use distinct task pools.
    pools=[{r.tobytes() for r in x[task==k]} for k in range(1,6)]
    print('Unique trace overlaps',[[len(a&b) for b in pools] for a in pools])
    for k,c,t in [(1,2,4),(2,4,1),(4,1,2)]:
        tr,ca,te=[np.flatnonzero(m) for m in [task==t,task==c,task==k]]
        # Exclude exact cross-task duplicates from fitting and calibration.
        keys=[r.tobytes() for r in x]
        test_keys={keys[i] for i in te}
        ca=np.array([i for i in ca if keys[i] not in test_keys])
        held=test_keys|{keys[i] for i in ca}
        tr=np.array([i for i in tr if keys[i] not in held])
        evaluate('LP'+str(k),'axis',features,y,tr,ca,te,task)
        # Secondary in-task transfer. Keep one instance per unique recording.
        from sklearn.model_selection import StratifiedKFold
        unique=np.array(list({keys[i]:i for i in te}.values()))
        folds=[unique[b] for _,b in StratifiedKFold(4,shuffle=True,random_state=73001).split(unique,y[unique])]
        for f in range(4):
            evaluate(f'withinLP{k}_{f}','axis',features,y,np.r_[folds[f-2],folds[f-3]],
                     folds[f-1],folds[f],task)
df=pd.DataFrame(rows)
assert len(df)==156
df.to_csv(out/'exp73_results.csv',index=False)
print(df[['dataset','features','policy','tp','fp','channels','lost','ap']].round(3).to_string(index=False))
