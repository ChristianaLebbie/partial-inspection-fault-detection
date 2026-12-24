"""Verify completed runs. Publish local summaries only when all ten pass."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp61_protected import (np,pd,root,load_ai4i,ai4i_realistic,hidden_mask,
    visible_mask,average_precision_score,StratifiedGroupKFold)
d=load_ai4i()
y=d.y
unit=np.unique(d.unit,return_inverse=True)[1]
n=unit.max()+1
base=root/'results'
tables=[]
counts=[]
selected=[]
for seed in range(6100,6110):
    stem=f'exp61_ai4i_seed{seed}'
    path=base/(stem+'.csv')
    if not path.exists():break
    t=pd.read_csv(path)
    choices=pd.read_csv(base/(stem+'_choices.csv'),float_precision='round_trip')
    with np.load(base/'predictions'/(stem+'.npz')) as z:
        p,a,f=z['scores'],z['alarm'],z['fold']
        assert np.array_equal(y,z['y']) and np.array_equal(d.unit,z['unit'])
        assert list(z['methods'])==list(t.method)==['current','history','stack','mixture60','maximum','protected']
        assert (t.seed==seed).all() and (choices.seed==seed).all()
        sch=ai4i_realistic(d,100+seed)
        h,v=hidden_mask(d,sch),visible_mask(d,sch)
        assert np.array_equal(z['hidden'],h) and np.array_equal(z['visible'],v)
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,d.unit)):
        assert np.array_equal(np.flatnonzero(f==k),te)
        assert not np.intersect1d(unit[tr],unit[te]).size
        c=choices[choices.fold==k]
        assert list(c.candidate)==list(range(63))
        cuts=[c.cut.iloc[0],c.cut.iloc[20],c.stack_cut.iloc[0]]
        for j,col in enumerate(['mixture60','maximum','protected'],3):
            g=c.iloc[:21] if j==3 else c.iloc[21:42] if j==4 else c.iloc[21:]
            eligible=g[(g.fa<=1)&(g.visible>=c.visible.iloc[0]-.01)]
            best=eligible.sort_values(['hidden','visible','fa','candidate'],ascending=[False,False,True,True]).iloc[0]
            assert c[col].sum()==1 and best[col]
            w=best.weight
            left=p[te,0]*(1-w)
            boost=1+.25*((sch[te]=='B')&(p[te,1]>p[te,0])&(best.candidate>=42))
            pred=left+w*p[te,1] if j==3 else np.maximum(left,w*p[te,2]*boost)
            assert np.allclose(p[te,j],pred)
            cuts.append(best.cut)
        assert np.array_equal(a[te],p[te]>cuts)
    for j in range(6):
        assert np.allclose(t.iloc[j,2:].astype(float),[average_precision_score(y,p[:,j]),a[y==1,j].mean(),
            a[y==0,j].mean()*100,a[h,j].mean(),a[v,j].mean()],atol=1e-10,rtol=0)
    def group(mask,other,scale):
        return [np.bincount(unit[mask],weights=scale*(a[mask,5].astype(float)-other[mask]),minlength=n),
                np.bincount(unit[mask],minlength=n)]
    counts.append([group(h,a[:,2],1),group(v,a[:,0],1),group(y==0,np.zeros(len(y)),100),group(h,a[:,3],1),group(h,a[:,4],1)])
    tables.append(t)
    selected.extend(choices[choices.protected].candidate)
    print(seed,'verified',selected[-5:])
if len(tables)==10:
    means=pd.concat(tables).groupby('method').mean(numeric_only=True).drop(columns='seed')
    rng=np.random.default_rng(6101)
    w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(1000)]).T
    stats=[]
    for j,key in enumerate(['hidden_minus_stack','visible_minus_current','FA_per100','hidden_minus_mixture60','hidden_minus_maximum']):
        c=np.array(counts)[:,j]
        draws=((c[:,0]@w)/(c[:,1]@w)).mean(0)
        assert np.isfinite(draws).all()
        values=c[:,0].sum(1)/c[:,1].sum(1)
        lo,hi=np.quantile(draws,[.025,.975])
        stats.append(dict(metric=key,mean=values.mean(),lower=lo,upper=hi,
            failed_seeds=int(((values<-.01) if j==1 else (values>1) if j==2 else (values<=0)).sum())))
    print(means,pd.DataFrame(stats),pd.Series(selected).value_counts())
    means.to_csv(base/'exp61_ai4i_means.csv')
    pd.DataFrame(stats).to_csv(base/'exp61_ai4i_paired.csv',index=False)
