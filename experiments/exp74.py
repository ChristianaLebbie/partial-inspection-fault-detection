"""Run with the UCI 447 and 138 ZIP paths, Python 3.11."""
from pathlib import Path
import hashlib,sys,zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from scipy.stats import binom
from sklearn.model_selection import StratifiedKFold

out=Path(__file__).resolve().parents[1]/'results'
def source(path,digest):
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    return zipfile.ZipFile(path)


rows=[]
def np_cut(neg):
    # Largest tolerated exceedance count with binomial lower tail <= .05.
    k=int(binom.ppf(.05,len(neg),.01))
    while k>=0 and binom.cdf(k,len(neg),.01)>.05:
        k-=1
    return None if k<0 else np.sort(neg)[-1-k]

def evaluate(site,x,y,tr,ca,te):
    q=[]
    for a in x:
        model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,max_features='sqrt',
                                   random_state=73001,n_jobs=1,class_weight='balanced')
        model.fit(a[tr],y[tr])
        q.append(np.rint(model.predict_proba(a)[:,1]*1000).astype(int))
    q=np.stack(q,axis=1)
    assert q.min()>=0 and q.max()<=1000
    assert not set(tr)&set(te) and not set(ca)&set(te)
    def splits():
        for seed in range(7401,7421):
            for f,(a,b) in enumerate(StratifiedKFold(4,shuffle=True,random_state=seed).split(te,y[te])):
                yield seed,f,a,b
        if site=='pump_rig_accumulator':
            yield 0,0,np.arange(16),np.arange(16,len(te))
    for seed,f,a,b in splits():
        normal=te[a][y[te[a]]==0]
        test=te[b]
        assert not set(normal)&set(test)
        for n in [1,3]:
            s=q[:,:n].sum(1)
            source_max=s[ca][y[ca]==0].max()
            neg=s[normal]
            local=neg.max()
            iqr=np.percentile(neg,75)-np.percentile(neg,25)
            for policy,cut in [('source',source_max),('local',local),
                               ('margin',local+iqr),('np95',np_cut(neg))]:
                active=cut is not None
                alarm=np.zeros(len(test),bool)
                cost=np.zeros(len(test),int)
                if active:
                    part=np.zeros(len(test),int)
                    for step in range(n):
                        buy=(part<=cut)&(part+1000*(n-step)>cut)
                        cost+=buy
                        part[buy]+=q[test[buy],step]
                    alarm=part>cut
                    assert np.array_equal(alarm,s[test]>cut)
                fault=y[test]==1
                rows.append(dict(dataset=site,seed=seed,fold=f,groups=n,policy=policy,
                    local_neg=len(normal),cut=cut,active=active,positives=sum(fault),
                    negatives=sum(~fault),tp=sum(alarm&fault) if active else None,
                    fp=sum(alarm&~fault) if active else None,acquired=cost.sum() if active else None,
                    deferred=0 if active else len(test),impossible=bool(active and cut>=1000*n)))

with source(sys.argv[1],'24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2') as z:
    level=np.loadtxt(z.open('profile.txt'))[:,3]
    y=(level<130).astype(int)
    ramp=[]
    for sensor in ['PS1','PS2','EPS1']:
        with z.open(sensor+'.txt') as f:
            x=np.stack([np.fromstring(line,sep=' ',count=100) for line in f])
        ramp.append(np.c_[x-x[:,0,None],np.diff(x,axis=1)])
    ix=np.arange(len(y))
    evaluate('pump_rig_accumulator',ramp,y,ix[:1323],ix[1323:1764],ix[1764:])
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

        te=np.array(list({keys[i]:i for i in te}.values()))
        evaluate('LP'+str(k),features,y,tr,ca,te)
d=pd.DataFrame(rows)
assert len(d)==2568
d.to_csv(out/'exp74_folds.csv',index=False)
r=d.groupby(['dataset','groups','policy','seed'])[['positives','negatives','tp','fp','acquired','deferred','impossible']].sum(min_count=1)
r['recall']=r.tp/r.positives
r['fpr']=r.fp/r.negatives
r.to_csv(out/'exp74_summary.csv')
print(r.xs(0,level='seed')[['tp','fp','negatives']])
print(r.xs('margin',level='policy').query('seed>0').groupby(level=[0,1]).agg(
    avg_tp=('tp','mean'),worst_fp=('fp','max'),avg_fp=('fp','mean'),blocked=('impossible','sum')))
