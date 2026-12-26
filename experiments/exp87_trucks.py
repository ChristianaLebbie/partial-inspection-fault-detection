"""One row per eligible truck. Run from repository root."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from scipy.stats import binomtest

fleet=pd.read_csv('data/scania/train_tte.csv').set_index('vehicle_id').sort_index()
assert fleet.index.is_unique and len(fleet)==23550
test=fleet.index[np.random.default_rng(75001).permutation(len(fleet))[16485:]]
def latest(frame):
    a=frame.loc[frame.time_step<=150]
    return a.loc[a.groupby('vehicle_id').time_step.idxmax()]
a=latest(pd.concat([latest(d) for d in pd.read_csv('data/scania/train_operational_readouts.csv',chunksize=40000)],ignore_index=True)).set_index('vehicle_id')
end=fleet.length_of_study_time_step
repair=fleet.in_study_repair.eq(1)
valid=(end>150)&(repair|(end>=250))
a=a.loc[a.index.intersection(fleet.index[valid])].sort_index()
assert a.index.is_unique and a.time_step.max()<=150
b=a.index.isin(test)
assert not set(a.index[b]).intersection(a.index[~b])
x=a.drop(columns='time_step').fillna(-1).to_numpy(dtype='float32')
assert x.shape[1]==105
y=(repair&(end<=250)).loc[a.index].to_numpy()
def stage(k):
    model=ExtraTreesClassifier(n_estimators=400,n_jobs=2,random_state=86001)
    tr=x[~b,:k]
    target=y[~b]
    oof=cross_val_predict(model,tr,target,cv=StratifiedKFold(5,shuffle=True,random_state=86001),method='predict_proba')[:,1]
    cut=np.sort(oof[target])[0 if k==52 else int(target.sum()-np.ceil(.98*target.sum()))]
    return model.fit(tr,target).predict_proba(x[b,:k])[:,1]>=cut,cut
go,pc=stage(52)
base,fc=stage(105)
truth=y[b]
p=int(truth.sum())
n=len(truth)-p
removed=int((~truth&base&~go).sum())
lost=int((truth&base&~go).sum())
fp=int((~truth&base&go).sum())
def upper(k,m):
    return binomtest(k,m,alternative='less').proportion_ci(.9875).high
out=dict(development=sum(~b),positive=p,negative=n,overlap=0,prefix=pc,full=fc,
         tp=int((truth&base&go).sum()),fp=fp,lost=lost,removed=removed,
         stopped=sum(~go),savings=(~go).mean()*53/105,loss_upper=upper(lost,p),
         fpr_upper=upper(fp,n),cost_p=binomtest(int(sum(~go)),n+p,.1*105/53,alternative='greater').pvalue,
         alarm_p=2.**(-removed))
print(out)
pd.DataFrame([out]).to_csv('results/exp87_trucks.csv',index=False)
