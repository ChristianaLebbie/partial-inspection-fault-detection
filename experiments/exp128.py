"""Run from repository root with NASA mill.zip in data/exp128_mill.zip."""
from pathlib import Path
import zipfile
import hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits

def read():
    p=Path('data/exp128_mill.zip')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='de9c8685cb0e07b4f39459dc282b49192a3ad660e9577ff99b68dc9994e35d27'
    with zipfile.ZipFile(p) as z:
        a=loadmat(z.open('mill.mat'),squeeze_me=True)['mill']
    rows=[]
    seen=set()
    for v in a:
        if not np.size(v['VB']) or not np.isfinite(v['VB']):
            continue
        x=np.stack([v[k] for k in ('smcAC','smcDC','vib_table','vib_spindle','AE_table','AE_spindle')],axis=1).astype(float)
        assert np.isfinite(x).all()
        key=hashlib.sha256(x.tobytes()).digest()
        assert key not in seen
        seen.add(key)
        feat=np.stack([np.log(np.sqrt((q*q).mean(0))+1e-10) for q in np.array_split(x,24)])
        rows.append((int(v['case']),int(v['VB']>=.30),feat))
    return [np.array(t) for t in zip(*rows)]

def score(x,y,tr,seed):
    mask=np.random.default_rng(seed).random(x.shape).argsort(2).argsort(2)<3
    obs=np.where(mask,x,np.nan)
    mu=np.nanmean(obs[tr],axis=(0,1))
    sd=np.nanstd(obs[tr],axis=(0,1))
    z=np.where(mask,(x-mu)/sd,0)
    hit=(abs(z[:,:,:2])>4).any(2)
    flag=np.stack([hit[:,max(0,i-11):i+1].any(1) for i in range(24)],1)
    hist=np.stack([z[:,max(0,i-5):i+1].mean(1) for i in range(24)],1)
    def model(j):
        f=np.concatenate([z[:,:,j:],hist[:,:,j:]],2)
        a=f.shape[2]
        m=LogisticRegression(max_iter=2000).fit(f[tr].reshape(-1,a),np.repeat(y[tr],24))
        return m.decision_function(f[~tr].reshape(-1,a)).reshape(-1,24)
    s,b=model(0),model(2)
    def mix(w):
        def logprob(a,c):
            return np.logaddexp(np.log1p(-w)-np.logaddexp(0,-a),np.log(w)-np.logaddexp(0,-c))
        return logprob(s,b)-logprob(-s,-b)
    f=flag[~tr]
    h=2.*f
    r=np.where(f,b,s)
    e,c=mix(.5),mix(.1)
    return np.stack([v.mean(1) for v in (r+h,e,c,e+h,c+h,s+h,r,s)]),f.sum(),f.any(1).sum()

def main():
    case,y,x=read()
    tr=case<=8
    assert set(case)==set(range(1,17))
    test=case[~tr]
    labels=y[~tr]
    print(len(y),tr.sum(),labels.sum(),len(labels))
    names=['routed','equal','fixed','equal_bonus','fixed_bonus','regular_bonus','switch_only','regular']
    scores=[]
    rows=[]
    for seed in range(1280,1283):
        v,flags,runs=score(x,y,tr,seed)
        scores.append(v)
        rows.append(dict(seed=seed,flags=flags,affected_runs=runs,test_runs=len(test),positives=labels.sum(),
                         **dict(zip(names,[ap(labels,k) for k in v]))))
    df=pd.DataFrame(rows)
    df.to_csv('results/exp128_masks.csv',index=False)
    print(df.to_string(index=False))
    a=np.stack(scores,axis=1)
    swaps=(np.arange(256)[:,None]>>(test-9))%2
    def diff(b):
        return sum(ap(labels,p)-ap(labels,q) for p,q in zip(a[0],b))/3
    results=[]
    for j in range(1,6):
        gain=diff(a[j])
        null=[sum(ap(labels,np.where(w,q,p))-ap(labels,np.where(w,p,q))
                  for p,q in zip(a[0],a[j]))/3 for w in swaps]
        assert np.isclose(null[0],gain) and np.allclose(null,-np.array(null)[::-1])
        results.append(dict(control=names[j],gain=gain,p=np.mean(np.array(null)>=gain-1e-12)))
    d=pd.DataFrame(results).sort_values('p')
    d['holm']=np.minimum(1,np.maximum.accumulate(d.p.to_numpy()*np.arange(5,0,-1)))
    print(d)
    d.to_csv('results/exp128_summary.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
