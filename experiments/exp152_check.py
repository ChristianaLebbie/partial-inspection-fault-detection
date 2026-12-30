"""Check the decision counts and pair first warnings by engine."""
from exp151 import *
folder=Path(sys.argv[1])
a=pd.read_csv(r/'exp152_fleets.csv')
ref=pd.read_csv(r/'exp151_fleets.csv')
old=pd.read_csv(r/'exp150_fleets.csv').query("method=='retain'").set_index(keys).sort_index()
assert len(a)==34*120
for name,t in a.groupby('method'):
    t=t.set_index(keys).sort_index()
    assert t.index.equals(old.index)
    for col in ['n','positive','near','first']: assert (t[col]==old[col]).all()
    assert (t.tp==old.tp+t.recovered-t.lost).all()
    assert (t.fp==old.fp+t.added-t.cleared).all()
    passed=(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)&(100*t.fp<=t.n)
    assert (passed==t.passed).all()
    if name=='balanced':
        assert passed.all()
        print(t[['overall','near_rate','far_rate']].max(),t[fields].sum())
        print(t.reset_index().groupby('panel')[['first_lost','lost','fp','near_rate']].agg({'first_lost':'sum','lost':'sum','fp':'sum','near_rate':'max'}))
cuts=pd.read_csv(r/'exp152_cuts.csv',converters={'stable_cut':float,'variable_cut':float,'stable':float,'variable_or_short':float}).set_index('method')
prev=pd.read_csv(r/'exp151_cuts.csv',converters={'stable_cut':float,'variable_cut':float,'stable':float,'variable_or_short':float}).set_index('method').loc['blend_8']
rows=[]
for j in range(15):
    for target in ['m7','m12']:
        with np.load(folder/f'{j}_{target}.npz') as x,np.load(folder/f'source_{j}_{target}.npz') as b:
            ix=x['first0']>0
            u=x['engine'][ix]
            stable=b['stable'][ix]
            src=logit(np.clip(b['prob'][ix],1e-10,1-1e-10))
            avg=logit(np.clip(x['scores'][ix],1e-10,1-1e-10)).mean(axis=1)
            eq=(src+avg)/2
            m=cuts.loc['w0.5_trend0']
            q=cuts.loc['w0.25_trend0']
            balanced=np.where(stable,eq>=m.stable_cut,.75*avg+.25*src>=q.variable_cut)
            for name,ctrl in [('blend_8',eq>=np.where(stable,prev.stable,prev.variable_or_short)),
                              ('blend_10',eq>=np.where(stable,m.stable_cut,m.variable_cut))]:
                rows.append(pd.DataFrame(dict(j=j,engine=u,panel=(u-100000)//10000,control=name,
                    saved=balanced&~ctrl,harmed=ctrl&~balanced,miss=~balanced,oldmiss=~ctrl)))
d=pd.concat(rows,ignore_index=True)
rng=np.random.default_rng(152)
records=[]
for name,t in d.groupby('control'):
    for check in [False,True]:
        z=t[t.j>=10] if check else t
        totals=np.zeros(10000)
        for p,g in z.groupby('panel'):
            for frame,method,k in [(a,'balanced','miss'),(ref,name,'oldmiss')]:
                sub=frame[(frame.panel==p)&(frame.method==method)]
                if check: sub=sub[sub.j>=10]
                assert sub.first_lost.sum()==g[k].sum()
            n=[100,259,100,248][p-1]
            delta=(g.saved.astype(int)-g.harmed.astype(int)).groupby(g.engine).sum()
            delta=np.pad(delta.to_numpy(),(0,n-len(delta)))
            samples=rng.choice(delta,(10000,n)).sum(axis=1)
            totals+=samples
            records.append([name,check,p,g.saved.sum(),g.harmed.sum(),*np.quantile(samples,[.025,.975])])
        records.append([name,check,0,z.saved.sum(),z.harmed.sum(),*np.quantile(totals,[.025,.975])])
out=pd.DataFrame(records,columns='control last_five panel saved harmed lower upper'.split())
out.to_csv(r/'exp152_paired.csv',index=False)
print(out.to_string(index=False))

