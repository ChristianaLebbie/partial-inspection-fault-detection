"""163. Engine-blocked calibration of residual warning recovery."""
from exp162 import read,sizes,np,pd,r,sys,Path,followup,threadpool_limits

def run(folder):
    d=read(folder)
    d[['extra','both','trend','now','level']]=(np.load(folder/'followup163.npy') if '--cached' in sys.argv else followup(folder))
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
    names=['ordered','maximum','tilt950','extra75','level75','margin','trend','combined']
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
            def evaluate(train):
                neg=train&~y
                c=max_by_j(scores,neg)
                m=scores[:,:2]-c[j,:2]
                mx=m.max(axis=1)
                low=m.min(axis=1)
                raw=np.column_stack([.75*mx+.25*low,mx,.95*mx+.05*low])
                delta=raw-max_by_j(raw,neg)[j]
                o,x,t=(delta>0).T
                base=o|(x&t)
                ref=base|(x&(w.extra.to_numpy()>=.75))
                level=ref|(x&(w.level.to_numpy()>=.75))
                return o,x,base,ref,level,x&~level,delta[:,2]
            tr=fold!=f
            vals=[]
            trend=w.trend.to_numpy()
            for seed in range(163,183 if main else 164):
                inner=np.full(len(ids),-1)
                rng=np.random.default_rng(seed)
                for p in range(1,5):
                    units=rng.permutation(np.flatnonzero(tr&(panels==p)))
                    inner[units]=np.arange(len(units))%5
                assert np.array_equal(inner[unit]<0,test)
                for h in range(5):
                    *_,ask,gap=evaluate(tr[unit]&(inner[unit]!=h))
                    ix=(inner[unit]==h)&ask&~y
                    vals.append(np.column_stack([unit[ix],gap[ix],trend[ix]]))
                if main and seed==163:
                    assert len(np.vstack(vals))==0
            a=np.vstack(vals)
            if main:
                # Diagnostic only. Never use these thresholds in primary results.
                o,x,base,ref,level,ask,gap=evaluate(~test)
                print('expanded calibration',len(np.unique(a[:,0])))
                diag=[]
                for q in [5,10,20]:
                    z=np.vstack(vals[:5*q])
                    U,V=z[:,1:].max(axis=0) if len(z) else [np.inf,np.inf]
                    for label,hit in [('margin',gap>U),('trend',trend>V),('combined',(gap>U)|(trend>V))]:
                        h=hit&ask&test
                        diag.append([q,len(np.unique(z[:,0])),U,V,label,first[h].sum(),size[h&y].sum(),size[h&~y].sum()])
                pd.DataFrame(diag,columns='partitions engines margin trend rule gained true_added false_added'.split()).to_csv(r/'exp163_sensitivity.csv',index=False)
                a=np.vstack(vals[:5])
            assert not np.intersect1d(a[:,0],unit[test]).size
            gm,gt=a[:,1:].max(axis=0) if len(a) else [np.inf,np.inf]
            cuts.append(['holdout' if main else str(158+step),f,len(np.unique(a[:,0])),gm,gt])
            o,x,base,ref,level,ask,gap=evaluate(~test)
            G=ask&(gap>gm)
            T=ask&(trend>gt)
            res[test]=np.column_stack([o,x,base,ref,level,level|G,level|T,level|G|T])[test]
            if main:
                hit=test&ask&(first>0)
                pd.DataFrame(dict(panel=panels[unit[hit]],engine=ids[unit[hit]]%10000,schedule=j[hit],
                     remaining=w.life.to_numpy()[hit],margin=G[hit],trend=T[hit])).to_csv(r/'exp163_cases.csv',index=False)
        for k,name in enumerate(names):
            flag=res[:,k]
            out=flag*size
            ix=fold[unit]>=0
            t=pd.DataFrame(dict(panel=np.arange(120)//30+1,j=np.arange(120)%30//2,corrupted=np.arange(120)%2,**subset,
               tp=count(group,out*y),fp=count(group,out*~y),near_fp=count(group,out*near),
               queries=count(group,size*res[:,1]*~res[:,2]),
               acquisitions=count(group,size*res[:,1]*~res[:,2])*(k>=3)*8,
               gain=count(group,first*flag*~res[:,4]),loss=count(group,first*~flag*res[:,4]),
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
    a.to_csv(r/'exp163_cells.csv',index=False)
    pd.DataFrame(cuts,columns=['split','fold','engines','margin','trend']).to_csv(r/'exp163_thresholds.csv',index=False)
    summary=pd.DataFrame(logs,columns='split method passed tp fp first_lost worst_near'.split())
    summary.to_csv(r/'exp163_summary.csv',index=False)
    print(summary.head(6).to_string(index=False))
    print(a.query("split=='holdout' and method in ['ordered','combined']").groupby(['panel','method'])[['first','first_lost','tp','fp','passed']].sum())
    stats=[]
    for name in names[:-1]:
        delta=paired['combined']-paired[name]
        rng=np.random.default_rng(159)
        samples=np.zeros((10000,4))
        for p in range(1,5):
            u=np.flatnonzero((panels==p)&(route==0))
            samples+=delta[rng.choice(u,(10000,len(u)))].sum(axis=1)
        for k,metric in enumerate(['first','true','false','net']):
            stats.append([name,metric,delta[:,k].sum(),*np.quantile(samples[:,k],[.025,.975])])
    stats=pd.DataFrame(stats,columns='control endpoint difference lower upper'.split())
    stats.to_csv(r/'exp163_paired.csv',index=False)
    print(stats.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2): run(Path(sys.argv[1]))





