"""161. Simulate same-cycle follow-up on unobserved groups."""
from exp153 import read,sizes
from exp151 import np,pd,r,sys,Path

from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

def followup(folder):
    root=r.parent/'data'
    train=[]; test=[]; labels=[]; engines=[]
    for k in range(1,5):
        a=np.loadtxt(root/f'cmapss/train_FD00{k}.txt')
        train.append(a)
        labels.extend(pd.Series(a[:,0]).groupby(a[:,0]).cumcount(ascending=False)<=30)
        b=np.loadtxt(root/f'exp64_external/test_FD00{k}.txt')
        test.append(b)
        engines.extend(100000+k*10000+b[:,0])
    a,b=np.vstack(train),np.vstack(test)
    scores={}
    # settings plus the eight newly available peers; never m7 or m12
    for group,peers in [('A',[8,9,13,14,15,17,20,21]),('C',[2,3,4,11,8,9,13,14])]:
        cols=[2,3,4]+[4+i for i in peers]
        model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=60,
            l2_regularization=5,early_stopping=False,random_state=161)
        model.fit(a[:,cols],labels)
        scores[group]=model.predict_proba(b[:,cols])[:,1]
        # Exploratory separate votes from two non-overlapping groups.
        votes=[]
        for subset in [peers[:4],peers[4:]]:
            x=[2,3,4]+[4+i for i in subset]
            model.fit(a[:,x],labels)
            votes.append(model.predict_proba(b[:,x])[:,1])
        scores[group+'both']=np.minimum(*votes)
    rows=[]
    for j in range(15):
        schedule=np.random.default_rng(150000+j).choice(list('ABC'),len(b),p=[1/3]*3)
        for target,g in [('m7','A'),('m12','C')]:
            ix=schedule==g
            with np.load(folder/f'{j}_{target}.npz') as z:
                assert np.array_equal(z['engine'],np.asarray(engines)[ix])
                assert np.array_equal(z['cycle'],b[ix,1])
            rows.extend([np.column_stack([scores[g][ix],scores[g+"both"][ix]])]*2)
    return np.concatenate(rows)

def run(folder):
    d=read(folder)
    d[['extra','both']]=followup(folder)
    ids=np.sort(d.engine.unique())
    panels=(ids-100000)//10000
    assert list(np.bincount(panels)[1:])==sizes
    def split(seed,holdout):
        rng=np.random.default_rng(seed)
        fold=np.zeros(len(ids),int)
        for p,n in enumerate(sizes,1):
            perm=rng.permutation(np.flatnonzero(panels==p))
            if holdout: fold[perm[:int(.6*n)]]=-1
            else:
                for i,g in enumerate(np.array_split(perm,5)): fold[g]=i
        return fold
    route=split(159,True)
    cell=((d.panel-1)*30+d.j*2+d.corrupted.astype(int)).to_numpy()
    whole=np.searchsorted(ids,d.engine)
    def count(i,x,n=120):
        return np.bincount(i,weights=x,minlength=n).astype('int64')
    def den(ix):
        return dict(n=count(cell[ix],d.neg.to_numpy()[ix]),near=count(cell[ix],d.band.to_numpy()[ix]),
            positive=count(cell[ix],(d.n-d.neg).to_numpy()[ix]),first=count(cell[ix],d['first'].to_numpy()[ix]))
    hold=den(route[whole]==0)
    full=den(np.ones(len(d),bool))
    use=(d.keep+d['add']>0).to_numpy()
    w=d.loc[use].reset_index(drop=True)
    del d
    unit=whole[use]
    group=cell[use]
    y=(w.life<=30).to_numpy()
    near=w.life.between(31,45).to_numpy()
    keep=w.keep.to_numpy()
    add=w['add'].to_numpy()
    first=w['first'].to_numpy()
    size=keep+add
    j=w.j.to_numpy()
    pool=(2*w.quarter-w.equal).to_numpy()
    spec=2*w.equal.to_numpy()-pool
    scores=np.column_stack([pool,spec,w.quarter,w.equal,.25*pool+.75*spec])
    names=['ordered','maximum','tilt950','extra25','extra75','extra90','both50','extra50']
    def max_by_j(x,idx):
        out=np.full((15,x.shape[1]),-np.inf)
        np.maximum.at(out,j[idx],x[idx])
        assert np.isfinite(out).all()
        return out
    cells=[]; logs=[]; cuts=[]; paired={}
    for step in range(11):
        main=step==0
        fold=route if main else split(158+step,False)
        subset=hold if main else full
        res=np.zeros((len(w),len(names)),bool)
        for f in range(1 if main else 5):
            test=fold[unit]==f
            neg=(~test)&(~y)
            assert not np.intersect1d(unit[test],unit[neg]).size
            c=max_by_j(scores,neg)
            m=scores[:,:2]-c[j,:2]
            mx=m.max(axis=1)
            ordered=.75*mx+.25*m.min(axis=1)
            raw=np.column_stack([ordered,mx,.95*mx+.05*m.min(axis=1)])
            cut=max_by_j(raw,neg)
            o,x,t=(raw[test]>cut[j[test]]).T
            base=o|(x&t)
            extra=w.extra.to_numpy()[test]
            both=w.both.to_numpy()[test]
            res[test]=np.column_stack([o,x,base,*[base|(x&(extra>=q)) for q in [.25,.75,.90]],base|(x&(both>=.5)),base|(x&(extra>=.5))])
            if main:
                request=x&~base
                for key,v in [('joint',extra),('both',both)]:
                    # Evaluation-only upper bound, never used for decisions.
                    bound=v[request&~y[test]].max()
                    print(key,'zero-FP ceiling',first[test][request&(v>bound)].sum())
                print('request engines',len(set(unit[test][request])),'negative engines',len(set(unit[test][request&~y[test]])))
            if main:
                cuts=pd.DataFrame(np.column_stack([c[:,:2],cut]),columns=['pool','specialist','ordered','maximum','tilt'])
        for k,name in enumerate(names):
            flag=res[:,k]
            out=flag*size
            ix=fold[unit]>=0
            t=pd.DataFrame(dict(panel=np.arange(120)//30+1,j=np.arange(120)%30//2,corrupted=np.arange(120)%2,**subset,
               tp=count(group,out*y),fp=count(group,out*~y),near_fp=count(group,out*near),
               queries=count(group,size*res[:,1]*~res[:,2]),
               new_first=count(group,first*flag*~res[:,2]),
               max_only=count(group,first*res[:,1]*~res[:,0]),
               rescued=count(group,first*res[:,1]*~res[:,0]*flag),
               forfeited=count(group,first*res[:,0]*~flag),
               first_lost=count(group,first*~flag*ix),recovered=count(group,flag*add*y),lost=count(group,~flag*keep*y*ix),
               cleared=count(group,~flag*keep*~y*ix),added=count(group,flag*add*~y)))
            assert ((t.n>t.near)&(t.near>0)).all()
            t['overall']=t.fp/t.n
            t['near_rate']=t.near_fp/t.near
            t['far_rate']=(t.fp-t.near_fp)/(t.n-t.near)
            t['passed']=t[['overall','near_rate','far_rate']].le(.01).all(axis=1)
            t['method']=name
            t['split']='holdout' if main else str(158+step)
            cells.append(t)
            logs.append([t.split.iloc[0],name,t.passed.sum(),t.tp.sum(),t.fp.sum(),t.first_lost.sum(),t.near_rate.max()])
            if main:
                paired[name]=np.stack([count(unit,x,len(ids)) for x in [first*flag,out*y,out*~y,out*y-out*~y]],axis=1)
    a=pd.concat(cells,ignore_index=True)
    a.to_csv(r/'exp161_cells.csv',index=False)
    cuts.to_csv(r/'exp161_thresholds.csv',index_label='j')
    summary=pd.DataFrame(logs,columns='split method passed tp fp first_lost worst_near'.split())
    summary.to_csv(r/'exp161_summary.csv',index=False)
    print(summary.head(6).to_string(index=False))
    print(a.query("split=='holdout' and method in ['ordered','extra50']").groupby(['panel','method'])[['first','first_lost','tp','fp','passed']].sum())
    stats=[]
    for name in names[:-1]:
        delta=paired['extra50']-paired[name]
        rng=np.random.default_rng(159)
        samples=np.zeros((10000,4))
        for p in range(1,5):
            u=np.flatnonzero((panels==p)&(route==0))
            samples+=delta[rng.choice(u,(10000,len(u)))].sum(axis=1)
        for k,metric in enumerate(['first','true','false','net']):
            stats.append([name,metric,delta[:,k].sum(),*np.quantile(samples[:,k],[.025,.975])])
    stats=pd.DataFrame(stats,columns='control endpoint difference lower upper'.split())
    stats.to_csv(r/'exp161_paired.csv',index=False)
    print(stats.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2): run(Path(sys.argv[1]))



