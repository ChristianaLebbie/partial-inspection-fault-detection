"""Experiment 144. Diagnostic evidence acquisition under partial inspection."""
from exp143 import load143,files,sys,np,pd,r,Clf,threadpool_limits
from exp131 import data,load_cmapss,apply_schedule,random_mix
from types import SimpleNamespace

def features(path,offset,reference):
    raw=np.loadtxt(r.parent/'data/exp96_mirror.txt')
    names=load_cmapss('FD001').X.columns
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{i}' for i in range(1,22)])[names]
    ds=SimpleNamespace(groups=load_cmapss('FD001').groups,y=raw[:,0])
    u=raw[:,0].astype(int)+200000
    t=raw[:,1].astype(int)
    mode=raw[:,2].round().astype(int)
    parts=[]
    for file in files(path):
        seed,target=file.stem.split('_')
        seed=int(seed)
        x=np.load(file)
        old=x[:,4]>0
        scheduled=apply_schedule(frame,random_mix(ds,seed+offset),ds.groups)
        take=scheduled[target].notna().to_numpy()
        keys=u*10000+t
        assert np.array_equal(keys[take],np.unique((x[:,0]*10000+x[:,1]).astype(int)))
        loc=np.searchsorted(keys,(x[old,0]*10000+x[old,1]).astype(int))
        assert take[loc].all()
        peers=[c for c in names if c!=target]
        mu,sd=reference[seed]
        z=(frame[peers]-mu[peers].loc[mode].to_numpy())/sd[peers].loc[mode].to_numpy()
        masked=z.where(scheduled[peers].notna())
        w=masked.groupby(u,sort=False)
        short=w.ewm(span=9,adjust=False,ignore_na=True).mean().droplevel(0)
        long=w.ewm(span=45,adjust=False,ignore_na=True).mean().droplevel(0)
        assert short.index.equals(frame.index) and long.index.equals(frame.index)
        current=masked.to_numpy()[loc]
        assert (np.isnan(current).sum(axis=1)==9).all()
        first=np.zeros(len(x),bool)
        q=np.flatnonzero(old&(x[:,2]==1)&(x[:,3]==0))
        first[q[np.unique(x[q,0],return_index=True)[1]]]=True
        parts.append((np.column_stack([current,short.to_numpy()[loc],(short-long).to_numpy()[loc],
                      raw[loc,2:5],t[loc]]).astype('f'),z.to_numpy()[loc].astype('f'),first[old],x[old,0],x[old,12]>0))
    return [np.concatenate(k) for k in zip(*parts)]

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
    rows=[]
    logs=[]
    saved={}
    for name in ['history','acquire']:
        base=sets[0][1]
        def matrix(record,idx):
            _,a,_,hist,extra,_,_=record
            z=[a.iloc[:,6:].to_numpy(dtype='f')[idx],hist[idx]]
            if name=='acquire': z.append(extra[idx])
            return np.column_stack(z)
        pred=[np.full((len(a),2),np.nan) for _,a,*_ in sets]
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
            # Negative denominators and additions for the calibration engines only.
            counts={}
            from exp139 import policies
            lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
            for file in (files(paths[0]) if i not in saved else []):
                seed,target=file.stem.split('_')
                x=np.load(file)
                added=policies(x,lim.loc[int(seed),target])['agreement3']&(x[:,4]<=0)
                for dirty in [False,True]:
                    mask=np.isin(x[:,0],cal)&(x[:,2]==0)&((x[:,3]>0)==dirty)
                    key=(int(seed),dirty)
                    counts[key]=counts.get(key,np.zeros(2,dtype=int))+[mask.sum(),(mask&added).sum()]
            counts=saved.setdefault(i,counts)
            thresholds=[]
            for key,(n,added) in counts.items():
                neg=v[(v.seed==key[0])&(v.dirty==key[1])&~v.truth].score
                need=max(0,len(neg)+added-int(.009*n))
                assert need<=len(neg)
                thresholds.append(np.nextafter(neg.nsmallest(need).max(),np.inf) if need else -np.inf)
            strict=max(thresholds)
            logs.append([name,i,safe,strict])
            for j,record in enumerate(sets):
                idx=record[1].u.isin(test).to_numpy()
                score=clf.decision_function(matrix(record,idx)[:,valid])
                pred[j][idx]=np.column_stack([score<safe,score<strict])
            print(name,i,flush=True)
        for (label,a,t,hist,extra,first,intact),out in zip(sets,pred):
            assert np.isfinite(out).all()
            for (seed,dirty),b in a.groupby(['seed','dirty']):
                n,gain,added=t.loc[seed,dirty]
                for h,mode in enumerate(['protect','budget']):
                    drop=out[b.index,h].astype(bool)
                    fp=(~b.truth).sum()
                    cleared=(drop&~b.truth).sum()
                    rows.append([label,seed,dirty,name,mode,n,fp,gain,added,cleared,(drop&b.truth).sum(),
                        (drop&b.truth&intact[b.index]).sum(),first[b.index].sum(),(first[b.index]&drop).sum(),
                        (fp+added-cleared)/n,len(b)*9 if name=='acquire' else 0])
    result=pd.DataFrame(rows,columns='group seed dirty evidence mode n fp recovered added cleared lost intact_lost first first_lost rate extra_readings'.split())
    result.to_csv(r/'exp144_results.csv',index=False)
    pd.DataFrame(logs,columns='evidence fold protect_cut budget_cut'.split()).to_csv(r/'exp144_calibration.csv',index=False)
    print(result.groupby(['evidence','mode']).agg({'rate':['max',lambda x:(x<=.01).sum()],'recovered':'sum','lost':'sum','cleared':'sum','first_lost':'sum','extra_readings':'sum'}).to_string())
if __name__=='__main__':
    assert len(sys.argv)==6
    with threadpool_limits(limits=1):
        main(sys.argv[1:])
