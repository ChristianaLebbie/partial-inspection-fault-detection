"""Retrospective diagnostics only. Run with exp88 validation, exp89 test folders."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.ensemble import ExtraTreesClassifier
from exp89 import score,root

val,test=map(Path,sys.argv[1:])
lock=pd.read_csv('results/exp89_lock.csv').set_index('model')
prior=pd.read_csv('results/exp89_test.csv').set_index('model')
names=['old','average']
out=Path('results')
def save(rows,key):
    frame=pd.DataFrame(rows)
    frame.to_csv(out/('exp90_'+key+'.csv'),index=False)
    print(frame.head(6).round(5).to_string(index=False),flush=True)

def cutoff(neg,rate):
    k=int(len(neg)*rate)
    return np.partition(neg,len(neg)-1-k)[-1-k]

seen=set(pd.read_csv(root/'train_tte.csv').vehicle_id)
metrics=[]
samples=[]
data=[]
for part,folder in [('validation',val),('test',test)]:
    path=folder/(part+'_operational_readouts.csv')
    s=score(path,test/'models')[names].astype(float)
    labels=pd.read_csv(folder/(part+'_labels.csv')).set_index('vehicle_id').class_label
    assert labels.index.is_unique and set(labels.index)==set(s.index) and not seen.intersection(s.index)
    seen.update(s.index)
    y=labels.loc[s.index].to_numpy()>0
    a=pd.read_csv(path,dtype='float32').sort_values(['vehicle_id','time_step'])
    assert not a.duplicated(['vehicle_id','time_step']).any()
    last=a.drop_duplicates('vehicle_id',keep='last').set_index('vehicle_id').loc[s.index].copy()
    last['visits']=a.groupby('vehicle_id').size()
    data.append(last.reset_index(drop=True))
    neg,pos=s.to_numpy()[~y],s.to_numpy()[y]
    samples.append((neg,pos))
    for j,name in enumerate(names):
        x=s[name].to_numpy()
        f=x>lock.at[name,'cut']
        tp,fp=sum(f&y),sum(f&~y)
        ref=(lock if part=='validation' else prior).loc[name]
        assert tp==ref.tp and fp==ref.fp
        row=dict(split=part,model=name,npos=sum(y),nneg=sum(~y),tp=tp,fp=fp,
            auc=roc_auc_score(y,x),ap=average_precision_score(y,x),
            pos_median=np.median(x[y]),neg_median=np.median(x[~y]))
        for rate,key in [(.0045,'045'),(.01,'1')]:
            c=cutoff(x[~y],rate)
            row['tp'+key]=sum(x[y]>c)
            row['fp'+key]=sum(x[~y]>c)
        metrics.append(row)
save(metrics,'ranking')

# Negative-tail drift and input shift. Never include IDs or outcome columns.
def distance(u,v):
    return ks_2samp(u[np.isfinite(u)],v[np.isfinite(v)],method='asymp').statistic
drift=[]
for col in data[0]:
    a,b=[d[col].to_numpy() for d in data]
    drift.append(dict(field=col,ks=distance(a,b),val_median=np.nanmedian(a),test_median=np.nanmedian(b)))
save(sorted(drift,key=lambda r:-r['ks']),'fields')
X=pd.concat(data,ignore_index=True).fillna(-1)
domain=np.repeat([0,1],list(map(len,data)))
rows=[]
for scope,cols in [('timing',['time_step','visits']),('sensors',list(X.columns[1:-1]))]:
    pred=cross_val_predict(ExtraTreesClassifier(n_estimators=80,min_samples_leaf=5,n_jobs=2,random_state=90001),
        X[cols],domain,cv=StratifiedKFold(5,shuffle=True,random_state=90001),method='predict_proba')[:,1]
    rows.append(dict(inputs=scope,split_auc=roc_auc_score(domain,pred)))
save(rows,'domain')

# Pair both models on the same resampled positive and negative vehicles.
rng=np.random.default_rng(90001)
valneg=samples[0][0]
neg,pos=samples[1]
diff=[]
cross=[]
for i in range(3000):
    boot=neg[rng.integers(len(neg),size=len(neg))]
    p=pos[rng.integers(len(pos),size=len(pos))]
    cal=valneg[rng.integers(len(valneg),size=len(valneg))]
    d=[]
    transfer=[]
    for j in range(2):
        d.append(np.mean(p[:,j]>cutoff(boot[:,j],.01)))
        c=cutoff(cal[:,j],.0045)
        transfer.extend([np.mean(neg[:,j]>c),np.mean(pos[:,j]>c)])
    diff.append(d[1]-d[0])
    cross.append(transfer)
rows=[]
for name,z in zip(['matched_recall_delta','old_fpr','old_recall','average_fpr','average_recall'],
                  [diff,*np.array(cross).T]):
    l,m,h=np.quantile(z,[.025,.5,.975])
    rows.append(dict(quantity=name,low=l,median=m,high=h))
save(rows,'bootstrap')

# Repeated local calibration simulations. Threshold data excluded from evaluation.
rows=[]
for j,name in enumerate(names):
    draws=[]
    for i in range(500):
        perm=rng.permutation(len(neg))
        cal,hold=perm[:2400],perm[2400:]
        c=cutoff(neg[cal,j],.0045)
        draws.append([np.mean(neg[hold,j]>c),np.mean(pos[:,j]>c)])
    f,r=np.array(draws).T
    rows.append(dict(model=name,negative_ks=distance(valneg[:,j],neg[:,j]),
        positive_ks=distance(samples[0][1][:,j],pos[:,j]),median_fpr=np.median(f),
        over_limit=np.mean(f>.01),median_recall=np.median(r)))
save(rows,'local')

# Paired DeLong covariance via positive and negative placement values.
from scipy.stats import norm
def placements(u,v):
    z=np.sort(v,axis=0)
    return np.column_stack([(np.searchsorted(z[:,j],u[:,j],'left')+
        np.searchsorted(z[:,j],u[:,j],'right'))/(2*len(v)) for j in range(2)])
vp=placements(pos,neg)
vn=1-placements(neg,pos)
np.testing.assert_allclose(vp.mean(0),vn.mean(0))
np.testing.assert_allclose(vp.mean(0),[m['auc'] for m in metrics[-2:]])
delta=vp.mean(0)[1]-vp.mean(0)[0]
se=np.sqrt(sum(np.var(v[:,1]-v[:,0],ddof=1)/len(v) for v in [vp,vn]))
save([dict(delta=delta,se=se,low=delta-1.96*se,high=delta+1.96*se,
           p=2*norm.sf(abs(delta/se)))],'auc')
