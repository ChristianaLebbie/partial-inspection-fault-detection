"""Retrospective audit of frozen 162 decisions. No new policy fitting."""
from exp162 import np,pd,read,r,sys,Path,followup,threadpool_limits

def reconstruct(folder):
    d=read(folder)
    d[['extra','both','trend','now','level']]=followup(folder)
    meta=[]
    for j in range(15):
        for target in [7,12]:
            with np.load(folder/f'{j}_m{target}.npz') as z:
                meta.extend([np.column_stack([z['cycle'],np.full(len(z['cycle']),target)])]*2)
    d[['cycle','sensor']]=np.vstack(meta)
    rng=np.random.default_rng(159)
    test=[]
    for _,t in d.groupby('panel'):
        ids=np.unique(t.engine)
        test.extend(rng.permutation(ids)[int(.6*len(ids)):])
    assert len(test)==284
    d=d[d.engine.isin(test)&(d.keep+d['add']>0)].copy()
    c=pd.read_csv(r/'exp162_thresholds.csv').set_index('j').loc[d.j]
    p=2*d.quarter-d.equal
    d['sp']=2*d.equal-p-c.specialist.to_numpy()
    d['pl']=p-c.pool.to_numpy()
    x=d[['pl','sp']].max(axis=1)
    m=d[['pl','sp']].min(axis=1)
    d['maximum']=x>0
    d['ordered']=.75*x+.25*m>c.ordered.to_numpy()
    d['gap']=.95*x+.05*m-c.tilt.to_numpy()
    d['tilt950']=d.ordered|(d.maximum&(d.gap>0))
    d['extra75']=d.tilt950|(d.maximum&(d.extra>=.75))
    d['level75']=d.extra75|(d.maximum&(d.level>=.75))
    d['count']=d.keep+d['add']
    return d

def audit(d):
    cells=pd.read_csv(r/'exp162_cells.csv')
    for method in ['maximum','ordered','tilt950','extra75','level75']:
        t=cells[(cells.split=='holdout')&(cells.method==method)]
        flag=d[method]
        n=d['count']*flag
        assert (n[d.life<=30].sum(),n[d.life>30].sum(),d.loc[flag,'first'].sum())==(t.tp.sum(),t.fp.sum(),(t['first']-t.first_lost).sum())
    rem=d[d.maximum&~d.level75]
    lost=rem[rem['first']>0]
    rev=d[~d.maximum&d.level75&(d['first']>0)]
    neg=rem[rem.life>30]
    cols='panel engine cycle sensor j life first count pl sp gap extra level trend now both'.split()
    for t in [lost,rev,neg]:
        print(t[cols].round(5).to_string(index=False))
    print('remaining',len(rem),rem['count'].sum())
    assert (len(lost),lost.engine.nunique(),len(rev),neg.engine.nunique(),neg['count'].sum())==(4,3,1,2,26)
    assert not lost.corrupted.any() and (neg.life==31).all()
    assert not (d.level75&(d.life>30)).any()
    records=[]
    for i,t in lost.iterrows():
        later=d[(d.engine==t.engine)&(d.sensor==t.sensor)&(d.j==t.j)&~d.corrupted&d.level75&(d.cycle>t.cycle)]
        assert len(later)
        records.append((i,int(later.cycle.min()-t.cycle)))
    delays=dict(records)
    rows=[]
    for label,frame in [('missed',lost),('reverse',rev),('nonurgent',neg)]:
        for i,t in frame.iterrows():
            rows.append(dict(kind=label,fleet=f'FD00{int(t.panel)}',unit=int(t.engine%10000),
                cycle=t.cycle,sensor=t.sensor,schedule=t.j,rul=t.life,corrupted=t.corrupted,
                replays=t['count'],delay=delays.get(i),current=t.extra,level=t.level,trend=t.trend))
    pd.DataFrame(rows).to_csv(r/'exp162_disagreements.csv',index=False)
    # Retrospective separability only. No cutoff exported for deployment.
    metrics=[]
    for col in ['extra','level','trend','now','both','gap']:
        peak=neg[col].max()
        above=lost[col]>peak
        metrics.append([col,peak,int(above.sum()),lost.loc[above,'engine'].nunique()])
    above=(lost.level>neg.level.max())|(lost.trend>neg.trend.max())
    assert above.sum()==3 and lost.loc[above,'engine'].nunique()==2
    pd.DataFrame(metrics,columns=['score','nonurgent_max','first_above','engines_above']).to_csv(
        r/'exp162_separation.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):
        audit(reconstruct(Path(sys.argv[1])))

