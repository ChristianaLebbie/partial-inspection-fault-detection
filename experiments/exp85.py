"""Run from repository root with official UCI 421 archive as argument."""
import sys, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from xgboost import XGBClassifier, XGBRegressor

archive=Path(sys.argv[1])
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89'
z=zipfile.ZipFile(archive)
rng=np.random.default_rng(85001)
def read(part):
    with z.open(f'aps_failure_{part}_set.csv') as f:
        while not (line:=f.readline()).startswith(b'class,'):
            assert line
        d=pd.read_csv(f,names=line.decode().strip().split(','),na_values='na')
    y=d.pop('class')
    assert set(y)=={'neg','pos'} and d.shape[1]==170
    return d,y.eq('pos').to_numpy()

x,y=read('training')
assert len(y)==60000
fit,route,select,cal=np.split(rng.permutation(len(y)),[30000,42000,48000])
opts=dict(n_jobs=2,random_state=85001,tree_method='hist',learning_rate=.08)
panels=[np.r_[0:34,i:i+34] for i in range(34,170,34)]
models=[XGBClassifier(**opts,n_estimators=150,max_depth=5).fit(x.iloc[fit,c],y[fit]) for c in panels]
def scores(d):
    return np.column_stack([m.predict_proba(d.iloc[:,c])[:,1] for m,c in zip(models,panels)])
def cut(s):
    return np.quantile(s,.995,axis=0,method='higher')
s=scores(x.iloc[route])
t=y[route,None]
q=np.quantile(s[~t[:,0]],[.9975,.995,.99],axis=0,method='higher')
utilities=[np.log(np.clip(np.where(t,s,1-s),1e-8,1)),((s[None,:,:]>q[:,None,:])==t).mean(0)]
routers=[]
for u in utilities:
    centered=u-u.mean(1,keepdims=True)
    routers.append([XGBRegressor(**opts,n_estimators=60,max_depth=3,min_child_weight=20).fit(
        x.iloc[route,:34],v,sample_weight=np.where(t[:,0],20.,1.)) for v in centered.T])
names=['fixed2','fixed3','fixed4','fixed5','log','tail']
def predict(d):
    s=scores(d)
    picks=[np.column_stack([m.predict(d.iloc[:,:34]) for m in group]).argmax(1) for group in routers]
    return np.column_stack([s]+[s[np.arange(len(d)),i] for i in picks])
v=predict(x.iloc[select])
hits=(v[y[select]]>cut(v[~y[select]])).sum(0)
best=int(hits[:-1].argmax())
threshold=cut(predict(x.iloc[cal[~y[cal]]]))
print('locked',names[best],hits,threshold,flush=True)
test,label=read('test')
assert len(test)==16000 and test.columns.equals(x.columns)
seen=pd.concat([x,test],ignore_index=True).duplicated().to_numpy()[len(x):]
truth=label[~seen]
alarm=predict(test.loc[~seen])>threshold
pos,neg=alarm[truth],alarm[~truth]
rows=[]
for j,name in enumerate(names):
    fp=int(neg[:,j].sum())
    bound=binomtest(fp,len(neg),alternative='less').proportion_ci(1-.025/6).high
    delta=pos[:,-1].astype(int)-pos[:,j]
    win,loss=int(sum(delta>0)),int(sum(delta<0))
    p=binomtest(win,win+loss).pvalue if win+loss else 1.
    boot=rng.multinomial(len(pos),np.array([win,loss,len(pos)-win-loss])/len(pos),20000)
    lo,hi=np.quantile((boot[:,0]-boot[:,1])/len(pos),[.0125,.9875])
    rows.append(dict(policy=name,selected=j==best,selection_hits=hits[j],threshold=threshold[j],
        excluded=seen.sum(),positive=len(pos),negative=len(neg),tp=pos[:,j].sum(),fp=fp,
        recall=pos[:,j].mean(),fpr=fp/len(neg),upper=bound,gained=win,lost=loss,p=p,
        delta_low=lo,delta_high=hi))
out=pd.DataFrame(rows)
out.to_csv('results/exp85.csv',index=False)
print(out.to_string(index=False))
