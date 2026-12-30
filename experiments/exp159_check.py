"""Independent holdout reconstruction and post hoc continuum of fixed weights."""
from exp153 import read,sizes
from exp151 import np,pd,Path,sys,r
a=pd.read_csv(r/'exp159_cells.csv')
assert len(a)==6600 and not a.duplicated(['split','method','panel','j','corrupted']).any()
ok=(100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)
assert (ok==a.passed).all() and ok[a.method=='ordered'].all()
g=a.groupby(['split','panel','j','corrupted'])
for col in ['positive','first','near','n']:
    assert g[col].nunique().max()==1
for x in [a.tp+a.lost-a.recovered,a.fp+a.cleared-a.added]:
    assert x.groupby([a[k] for k in ['split','panel','j','corrupted']]).nunique().max()==1
v=read(Path(sys.argv[1]))
rng=np.random.default_rng(159)
cal=[]
for p,n in enumerate(sizes,1):
    u=np.unique(v.loc[v.panel==p,'engine'])
    assert len(u)==n
    cal.extend(rng.permutation(u)[:int(.6*n)])
assert len(set(cal))==423
v=v[v.keep+v['add']>0].copy()
v['p']=2*v.quarter-v.equal
v['s']=2*v.equal-v.p
v['slope']=v.s-v.p
v['cal']=v.engine.isin(cal)
blocks=[]
for j,t in v.groupby('j'):
    dev=t[t.cal&(t.life>30)]
    b=t[~t.cal].copy()
    assert not set(b.engine)&set(dev.engine)
    def score(x):
        p=x.p-dev.p.max()
        s=x.s-dev.s.max()
        return .75*np.maximum(p,s)+.25*np.minimum(p,s)
    b['ordered']=score(b)>score(dev).max()
    # A candidate must exceed every negative calibration line. Only
    # non-dominated negatives can constrain any convex combination.
    z=dev[['p','s','slope']].drop_duplicates().sort_values(['p','s'],ascending=False)
    z=z[z.s>z.s.cummax().shift(fill_value=-np.inf)]
    lo=np.full(len(b),-np.inf)
    hi=-lo
    for row in z.itertuples():
        diff=b.p.to_numpy()-row.p
        slope=b.slope.to_numpy()-row.slope
        cross=np.divide(-diff,slope,out=np.zeros_like(diff),where=slope!=0)
        lo=np.maximum(lo,np.where(slope>0,cross,-np.inf))
        hi=np.minimum(hi,np.where(slope<0,cross,np.inf))
        lo[(slope==0)&(diff<=0)]=np.inf
    b['lo']=lo
    b['hi']=hi
    blocks.append(b)
b=pd.concat(blocks,ignore_index=True)
b['tp']=(b.keep+b['add'])*(b.life<=30)
b['fp']=(b.keep+b['add'])*(b.life>30)
b['early']=b['first']
for name,w in [('fixed25',.25),('fixed50',.5),('fixed75',.75),('ordered',None)]:
    flag=b.ordered if w is None else (b.lo<w)&(w<b.hi)
    z=a[(a.method==name)&(a.split=='holdout')]
    assert (b.loc[flag,'tp'].sum(),b.loc[flag,'fp'].sum(),b.loc[flag,'early'].sum())==(z.tp.sum(),z.fp.sum(),z['first'].sum()-z.first_lost.sum())
    print(name,'verified')
valid=b[(b.lo<b.hi)&(b.lo<1)&(b.hi>0)]
edge=np.unique(np.clip(np.r_[0.,1.,valid.lo,valid.hi],0,1))
points=np.unique(np.r_[edge,(edge[1:]+edge[:-1])/2,.25,.5,.75])
out=pd.DataFrame({'weight':points})
for k in ['tp','fp','early']:
    def count(col,side):
        x=valid.sort_values(col)
        return np.r_[0,x[k].cumsum()][np.searchsorted(x[col],points,side=side)]
    out[k]=count('lo','left')-count('hi','right')
assert (out[['tp','fp','early']]>=0).all().all()
print('points',len(out),'maxima',out.max().to_dict())
print(out.nlargest(2,'tp'),out.nlargest(2,'early'))
out.to_csv(r/'exp159_fixed_frontier.csv',index=False)

