"""Run-held-out IMS location study. No ground truth onset is assumed."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
root=Path(__file__).resolve().parents[1]
base=root/'results'
locations={1:[2,3],2:[0],3:[2]}
runs={}
hashes=[]
for k in locations:
    path=root/'data'/'exp66'/f'test{k}_features.csv'
    hashes.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name)
    df=pd.read_csv(path)
    df=df[df.channel==df.groupby('bearing').channel.transform('min')]
    scores=df.pivot(index='timestamp',columns='bearing',values='rms').sort_index()
    assert list(scores.columns)==[1,2,3,4] and scores.shape==([0,2156,984,6324][k],4)
    runs[k]=scores.to_numpy(float)
    assert np.isfinite(runs[k]).all()
(base/'exp66_ims_sha256.txt').write_text('\n'.join(hashes)+'\n')

def inputs(k,s,seed):
    raw=runs[k]
    n=len(raw)
    rng=np.random.default_rng(100*seed+k)
    r=np.arange(n)
    first=rng.integers(4,size=n) if s=='random' else (r+rng.integers(4))%4
    obs=np.full(raw.shape,np.nan)
    obs[r,first]=raw[r,first]
    ref=obs[:n//5]
    med=np.nanmedian(ref,axis=0)
    scale=np.maximum(.01*med,np.nanmedian(abs(ref-med),axis=0))
    shown=(obs-med)/scale
    last=pd.DataFrame(shown).ffill().shift().to_numpy()
    age=r[:,None]-pd.DataFrame(np.where(np.isnan(shown),np.nan,r[:,None])).ffill().shift().to_numpy()
    avg=np.full_like(last,np.nan)
    for j in range(4):
        val=pd.Series(shown[:,j]).dropna().rolling(5,min_periods=1).mean()
        avg[:,j]=val.reindex(r).ffill().shift().to_numpy()
    candidates=(first[:,None]+np.arange(1,4))%4
    rr=r[:,None]
    feat=np.stack([last[rr,candidates],avg[rr,candidates],age[rr,candidates],
                   np.repeat(shown[r,first,None],3,axis=1)],axis=2)
    assert np.isfinite(feat[int(.8*n):]).all()
    return first,candidates,feat,rng

def training(train,s):
    inputs_all=[]
    labels=[]
    counts=np.zeros(4)
    for k in train:
        for seed in range(6610,6615):
            a,b,f,_=inputs(k,s,seed)
            raw=runs[k]
            obs=np.full_like(raw,np.nan)
            obs[np.arange(len(a)),a]=raw[np.arange(len(a)),a]
            ref=obs[:len(a)//5]
            med=np.nanmedian(ref,axis=0)
            z=(raw-med)/np.maximum(.01*med,np.nanmedian(abs(ref-med),axis=0))
            r=np.arange(int(.9*len(a)),len(a))
            best=z[r[:,None],b[r]].argmax(1)
            counts+=np.bincount(b[r,best],minlength=4)
            inputs_all.append(f[r].reshape(-1,4))
            labels.append((best[:,None]==np.arange(3)).astype(int).ravel())
    model=XGBClassifier(n_estimators=80,max_depth=3,learning_rate=.05,n_jobs=1,random_state=6610)
    model.fit(np.vstack(inputs_all),np.concatenate(labels))
    return model,counts

rows=[]
for k,train in [(1,[2]),(2,[1]),(3,[1,2])]:
    assert k not in train
    for s in ['random','rotating']:
        model,counts=training(train,s)
        for seed in range(6610,6630):
            a,b,f,rng=inputs(k,s,seed)
            r=np.arange(int(.8*len(a)),len(a))
            pred=model.predict_proba(f[r].reshape(-1,4))[:,1].reshape(-1,3)
            for name,choice in [('learned',pred.argmax(1)),('last',f[r,:,0].argmax(1)),
                                ('fixed',counts[b[r]].argmax(1)),('uniform',rng.integers(3,size=len(r)))]:
                follow=b[r,choice]
                assert (follow!=a[r]).all()
                for width in [5,10,20]:
                    hidden=(r>=int((100-width)*len(a)/100))&~np.isin(a[r],locations[k])
                    rows.append([k,s,seed,width,name,hidden.sum(),np.isin(follow[hidden],locations[k]).sum()])
t=pd.DataFrame(rows,columns=['run','schedule','seed','last_percent','method','eligible','hits'])
t.to_csv(base/'exp66_ims.csv',index=False)
agg=t.groupby(['run','schedule','last_percent','method'])[['eligible','hits']].sum()
agg['rate']=agg.hits/agg.eligible
agg.to_csv(base/'exp66_ims_summary.csv')
print(agg.rate.unstack().round(4))
