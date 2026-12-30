"""Recreate the frozen paired scores. Output stays local and is not published."""
from exp144 import features,data,pd,np,Clf,load143,threadpool_limits,sys
from pathlib import Path
def main(paths):
    ref={}
    for seed in range(131000,131003):
        d=data(seed)
        d=d[(d.part==0)&(d.cycle<=40)]
        g=d.filter(regex='^m').groupby(d.c1.round().astype(int))
        ref[seed]=(g.mean(),g.std())
    sets=[]
    for path,label,offset in zip(paths,['original','repeat','third','new','fresh'],[13800,13900,14000,14200,14400]):
        a,t=load143(path)
        hist,extra,first,u,intact=features(path,offset,ref)
        assert np.array_equal(u,a.u)
        sets.append((label,a,t,hist,extra,first,intact))
        print('prepared',label,flush=True)
    ids=np.unique(sets[0][1].u)
    assert len(ids)==218
    folds=np.array_split(np.random.default_rng(140).permutation(ids),5)
    folder=Path(sys.argv[6])
    folder.mkdir(exist_ok=False)
    thresholds=pd.read_csv(r/'exp144_calibration.csv').set_index(['evidence','fold'])
    history={}
    logs=[]
    for name in ['history','acquire']:
        base=sets[0][1]
        def matrix(record,idx):
            _,a,_,hist,extra,_,_=record
            z=[a.iloc[:,6:].to_numpy(dtype='f')[idx],hist[idx]]
            if name=='acquire': z.append(extra[idx])
            return np.column_stack(z)
        pred=[np.full(len(a),np.nan) for _,a,*_ in sets]
        for i,test in enumerate(folds):
            cal=folds[(i+1)%5]
            train=~base.u.isin(np.r_[test,cal]).to_numpy()
            features_train=matrix(sets[0],train)
            valid=np.isfinite(features_train).any(axis=0)
            clf=Clf(max_iter=110,max_leaf_nodes=12,min_samples_leaf=80,l2_regularization=8,
                  early_stopping=False,random_state=143).fit(features_train[:,valid],base.truth.to_numpy()[train])
            va=base.u.isin(cal).to_numpy()
            v=base[va].copy()
            v['score']=clf.decision_function(matrix(sets[0],va)[:,valid])
            safe=v.loc[v.truth,'score'].min()
            ref=thresholds.loc[name,i]
            assert np.isclose(ref.protect_cut,safe)
            if name=='history':
                history[i]=v.score.to_numpy()
            else:
                np.save(folder/f'positive_{i}.npy',np.column_stack([history[i],v.score.to_numpy()])[v.truth])
                joint=np.maximum(history[i],v.score.to_numpy())
                logs.append([i,min(0.,joint[v.truth].min())])
            for j,record in enumerate(sets):
                idx=record[1].u.isin(test).to_numpy()
                pred[j][idx]=clf.decision_function(matrix(record,idx)[:,valid])
            print(name,i,flush=True)
        for (label,a,t,hist,extra,first,intact),out in zip(sets,pred):
            assert np.isfinite(out).all()
            np.save(folder/f'{name}_{label}.npy',out)
            if name=='history':
                frame=a[['seed','dirty','u','truth']].copy()
                frame['first']=first
                frame['intact']=intact
                frame['fold']=a.u.map({u:i for i,f in enumerate(folds) for u in f})
                frame.to_csv(folder/f'{label}.csv',index=False)
                t.to_csv(folder/f'{label}_counts.csv')
    pd.DataFrame(logs,columns=['fold','joint_cut']).to_csv(r/'exp145_calibration.csv',index=False)
if __name__=='__main__':
    from exp144 import r
    assert len(sys.argv)==7
    with threadpool_limits(limits=1):
        main(sys.argv[1:])

