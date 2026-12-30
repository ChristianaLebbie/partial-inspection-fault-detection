"""159. Disjoint calibration, fixed contrasts, no evaluation tuning."""
from exp153 import read,sizes
from exp151 import np,pd,r,sys,Path

def run(folder):
    d=read(folder)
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
    names=['fixed25','fixed50','fixed75','maximum','ordered']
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
        res=np.zeros((len(w),5),bool)
        for f in range(1 if main else 5):
            test=fold[unit]==f
            neg=(~test)&(~y)
            assert not np.intersect1d(unit[test],unit[neg]).size
            c=max_by_j(scores,neg)
            m=scores[:,:2]-c[j,:2]
            mx=m.max(axis=1)
            ordered=.75*mx+.25*m.min(axis=1)
            raw=np.column_stack([scores[:,2:],mx,ordered])
            cut=max_by_j(raw,neg)
            assert (raw[neg]<=cut[j[neg]]).all()
            res[test]=raw[test]>cut[j[test]]
            if main:
                cuts=pd.DataFrame(np.column_stack([c[:,:2],cut]),columns=['pool','specialist']+names)
        for k,name in enumerate(names):
            flag=res[:,k]
            out=flag*size
            ix=fold[unit]>=0
            t=pd.DataFrame(dict(panel=np.arange(120)//30+1,j=np.arange(120)%30//2,corrupted=np.arange(120)%2,**subset,
               tp=count(group,out*y),fp=count(group,out*~y),near_fp=count(group,out*near),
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
    a.to_csv(r/'exp159_cells.csv',index=False)
    cuts.to_csv(r/'exp159_thresholds.csv',index_label='j')
    summary=pd.DataFrame(logs,columns='split method passed tp fp first_lost worst_near'.split())
    summary.to_csv(r/'exp159_summary.csv',index=False)
    print(summary.head().to_string(index=False))
    print(a.query("split=='holdout' and method in ['ordered','fixed25']").groupby(['panel','method'])[['first','first_lost','tp','fp','passed']].sum())
    stats=[]
    for name in names[:-1]:
        delta=paired['ordered']-paired[name]
        rng=np.random.default_rng(159)
        samples=np.zeros((10000,4))
        for p in range(1,5):
            u=np.flatnonzero((panels==p)&(route==0))
            samples+=delta[rng.choice(u,(10000,len(u)))].sum(axis=1)
        for k,metric in enumerate(['first','true','false','net']):
            stats.append([name,metric,delta[:,k].sum(),*np.quantile(samples[:,k],[.025,.975])])
    stats=pd.DataFrame(stats,columns='control endpoint difference lower upper'.split())
    stats.to_csv(r/'exp159_paired.csv',index=False)
    print(stats.to_string(index=False))
if __name__=='__main__':
    run(Path(sys.argv[1]))

