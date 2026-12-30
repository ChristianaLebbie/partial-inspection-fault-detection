"""Cross-check on previously studied C-MAPSS test engines."""
from exp153 import read,sizes,limits
from exp151 import *
v=read(Path(sys.argv[1]))
old=pd.read_csv(r/'exp150_fleets.csv').query("method=='frozen'").set_index(keys).sort_index()
totals=v.groupby(keys)[['neg','band']].sum()
assert np.array_equal(totals,old[['n','near']])
ids=np.sort(v.engine.unique())
assert len(ids)==707
rng=np.random.default_rng(153)
route={}
for p,n in enumerate(sizes,1):
    u=ids[(ids-100000)//10000==p]
    assert len(u)==n
    for i,group in enumerate(np.array_split(rng.permutation(u),5)):
        route.update(dict.fromkeys(group,i))
v['fold']=v.engine.map(route)

w=v[(v.keep+v['add'])>0].copy().reset_index(drop=True)
w['pool']=2*w.quarter-w.equal
w['specialist']=2*w.equal-w.pool
names=['pool','specialist','quarter','equal','balanced']
for fold in range(5):
    dev=w[(w.fold!=fold)&(w.life>30)]
    mask=w.fold==fold
    for name in names:
        limits_j=dev.groupby('j')[name].max()
        w.loc[mask,name+'_margin']=w.loc[mask,name]-w.loc[mask,'j'].map(limits_j)
w['endpoints_margin']=w[['pool_margin','specialist_margin']].max(axis=1)
names=names+['endpoints']
# All warnings require confirmation, including new ones.
def metrics(ok,name,mode):
    y=w.life<=30
    near=w.life.between(31,45)
    out=(w.keep+w['add'])*ok
    z=pd.DataFrame(dict(tp=out*y,fp=out*(~y),near_fp=near*out,first_lost=w['first']*(~ok),lost=w.keep*y*(~ok),
                        recovered=w['add']*y*ok,added=w['add']*(~y)*ok))
    t=z.groupby([w[k] for k in keys]).sum().reindex(old.index,fill_value=0)
    t[['n','near','positive','first']]=old[['n','near','positive','first']]
    t['passed']=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
    print(mode,name,t[['tp','fp','first_lost','recovered','added','passed']].sum().tolist())
    return t.reset_index().assign(method=name,mode=mode)
tables=[metrics(w[n+'_margin']>0,n,'blocked') for n in names]
v['keep']+=v['add']
v['add']=0
v.loc[v.keep>0,[n+'_margin' for n in names]]=w[[n+'_margin' for n in names]].to_numpy()
matches=[]
for key,g in v.groupby(keys):
    opts=[limits(g,n+'_margin') for n in names]
    fp=max(set.intersection(*(set(o) for o in opts)))
    matches.append([*key,fp,*[o[fp] for o in opts]])
cuts=pd.DataFrame(matches,columns=keys+['matched_fp']+names).set_index(keys)
aligned=cuts.reindex(pd.MultiIndex.from_frame(w[keys]))
changes=[]
for n in names:
    flag=w[n+'_margin']>aligned[n].to_numpy()
    t=metrics(flag,n,'retrospective')
    assert t.passed.all() and np.array_equal(t.fp,cuts.matched_fp)
    tables.append(t)
    for field,weights in [('first',w['first']),('urgent',(w.keep+w['add'])*(w.life<=30))]:
        diff=(weights*((w.endpoints_margin>aligned.endpoints.to_numpy()).astype(int)-flag.astype(int))).groupby(w.engine).sum().reindex(ids,fill_value=0)
        samples=np.zeros(10000)
        for p,num in enumerate(sizes,1):
            vals=diff.to_numpy()[(ids-100000)//10000==p]
            samples+=rng.choice(vals,(10000,num)).sum(axis=1)
        changes.append([n,field,diff.sum(),*np.quantile(samples,[.025,.975])])
pd.concat(tables).to_csv(r/'exp157_fleets.csv',index=False)
out=pd.DataFrame(changes,columns=['control','endpoint','net','lower','upper'])
out.to_csv(r/'exp157_comparison.csv',index=False)
print(out.to_string(index=False))

