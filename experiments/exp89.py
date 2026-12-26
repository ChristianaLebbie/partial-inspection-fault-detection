"""Run from repository root. Fit and freeze without reading test data."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from exp88 import blocks,extract

root=Path('data/scania')
train=root/'train_operational_readouts.csv'
def classifier(seed):
    return XGBClassifier(n_estimators=160,max_depth=5,learning_rate=.07,
                         n_jobs=2,random_state=seed,tree_method='hist')

def features(path,fleet=None):
    rng=np.random.default_rng(89001)
    pieces=[]
    seen=set()
    columns=pd.read_csv(train,nrows=0).columns
    assert columns.equals(pd.read_csv(path,nrows=0).columns)
    groups=[np.flatnonzero(columns[2:].str.startswith(key+'_')) for key in
            sorted(set(c.split('_')[0] for c in columns[2:]))]
    for a in blocks(path):
        a=a.sort_values(['vehicle_id','time_step']).reset_index(drop=True)
        ids=a.vehicle_id.to_numpy(dtype=int)
        assert not seen.intersection(ids)
        seen.update(ids)
        time=a.time_step.to_numpy()
        x=a.iloc[:,2:].to_numpy()
        if fleet is None:
            idx=np.flatnonzero(~a.vehicle_id.duplicated(keep='last'))
            y=np.zeros(len(ids),bool)
        else:
            m=fleet.loc[ids]
            gap=m.length_of_study_time_step.to_numpy()-time
            y=m.in_study_repair.eq(1).to_numpy()&(gap>=0)&(gap<=48)
            rank=pd.Series(rng.random(len(ids))).where(gap>=0).groupby(ids).rank()
            idx=np.flatnonzero(rank<=4)
        first=np.maximum.accumulate(np.where(np.r_[True,ids[1:]!=ids[:-1]],np.arange(len(ids)),0))[idx]
        j=np.maximum(first,idx-1)
        k=np.maximum(first,idx-5)
        recent=time[idx]-time[j]
        prior=time[j]-time[k]
        u,v,w=x[idx],x[j],x[k]
        r=(u-v)/np.where(recent>0,recent,np.nan)[:,None]
        h=(v-w)/np.where(prior>0,prior,np.nan)[:,None]
        out=[time[idx],u,recent,r,idx-first,prior,time[idx]-time[first]]
        for g in groups:
            left,right=r[:,g],h[:,g]
            ok=(left>=0).all(1)&(right>=0).all(1)
            # Suppress comparisons with missing or decreasing endpoints.
            now=np.where(ok,left.sum(1),np.nan)
            past=np.where(ok,right.sum(1),np.nan)
            out.extend([ok,now,past,np.log1p(now)-np.log1p(past)])
            if len(g)>1:
                p=left/np.where(now>0,now,np.nan)[:,None]
                q=right/np.where(past>0,past,np.nan)[:,None]
                out.extend([np.sqrt(.5*((np.sqrt(p)-np.sqrt(q))**2).sum(1)),
                            np.abs(p-q).max(1)])
        pieces.append((ids[idx],y[idx],np.column_stack(out).astype('float32')))
    return tuple(np.concatenate(z) for z in zip(*pieces))

widths={'current':106,'trend':212,'history':283}
def score(path,folder):
    ids,_,a=features(path)
    assert len(set(ids))==len(ids)
    scores={}
    for name,k in dict(old=212,**widths).items():
        model=classifier(0)
        model.load_model(folder/(name+'.ubj'))
        if name=='old':
            oldids,_,old=extract(path)
            assert np.array_equal(oldids,ids)
            data=old
        else:
            data=a[:,:k]
        scores[name]=model.predict_proba(data)[:,1]
    scores['average']=(scores['history']+scores['trend'])/2
    return pd.DataFrame(scores,index=ids)

def main(validation,folder):
    folder.mkdir(exist_ok=True)
    fleet=pd.read_csv(root/'train_tte.csv').set_index('vehicle_id').sort_index()
    assert fleet.index.is_unique and len(fleet)==23550
    fleet['part']=0
    fleet.iloc[np.random.default_rng(88001).permutation(len(fleet)),-1]=np.repeat([0,1,2],[14130,4710,4710])
    ids,y,x=extract(train,fleet)
    fit=fleet.loc[ids].part.to_numpy()==0
    classifier(88001).fit(x[fit],y[fit]).save_model(folder/'old.ubj')
    del x
    ids,y,x=features(train,fleet)
    print('sample',x.shape,y.sum(),flush=True)
    assert x.shape[1]==widths['history']
    for name,k in widths.items():
        classifier(89001).fit(x[:,:k],y).save_model(folder/(name+'.ubj'))
        print(name,flush=True)
    del x
    s=score(validation/'validation_operational_readouts.csv',folder)
    labels=pd.read_csv(validation/'validation_labels.csv').set_index('vehicle_id').class_label
    assert len(s)==5046 and set(s.index)==set(labels.index) and not set(s.index)&set(fleet.index)
    target=labels.loc[s.index].to_numpy()>0
    assert (int((s.old>np.float32(.75820094))[target].sum()),int((s.old>np.float32(.75820094))[~target].sum()))==(3,45)
    rows=[]
    for name in s:
        cut=float(np.sort(s[name].to_numpy()[~target])[-1-int(.0045*sum(~target))])
        alarm=s[name].to_numpy().astype(float)>cut
        rows.append(dict(model=name,cut=cut,tp=sum(alarm&target),fp=sum(alarm&~target)))
    d=pd.DataFrame(rows)
    d['selected']=False
    d.loc[[d.tp.iloc[:3].idxmax(),d.tp.iloc[3:].idxmax()],'selected']=True
    d.to_csv('results/exp89_lock.csv',index=False)
    print(d)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
