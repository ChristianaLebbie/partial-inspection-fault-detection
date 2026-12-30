"""Post hoc transfer of the monotone rejection region. No evaluation labels used to choose actions."""
from exp145 import np,pd,r,sys,Path

def dominated(h,a,positive):
    p=positive[positive[:,0].argsort()]
    j=np.searchsorted(p[:,0],h,side='right')
    return a<np.r_[np.inf,np.minimum.accumulate(p[:,1])][j]

def run(folder):
    sets=[]
    for label in ['original','repeat','third','new','fresh']:
        d=pd.read_csv(folder/f'{label}.csv')
        d['h']=np.load(folder/f'history_{label}.npy')
        d['a']=np.load(folder/f'acquire_{label}.npy')
        d['group']=label
        sets.append(d)
    d=pd.concat(sets,ignore_index=True)
    d['veto']=False
    d['oracle']=False
    d['joint']=False
    for f,part in d.groupby('fold'):
        p=np.load(folder/f'positive_{f}.npy')
        test=part[part.h<0]
        d.loc[test.index,'veto']=dominated(test.h.values,test.a.values,p)
        # Bound only: one region per fold across all conditions, no history screen.
        d.loc[part.index,'oracle']=dominated(part.h.values,part.a.values,part.loc[part.truth,['h','a']].values)
        d.loc[part.index,'joint']=(part.h<min(0,np.max(p,axis=1).min()))&(part.a<min(0,np.max(p,axis=1).min()))
        assert not dominated(p[:,0],p[:,1],p).any()
    assert not (d.truth&d.oracle).any()
    original=pd.read_csv(r/'exp145_results.csv').query("method=='select'").set_index(['group','seed','dirty'])
    out=[]
    for k,g in d.groupby(['group','seed','dirty']):
        z=original.loc[k]
        assert (g.joint&g.truth).sum()==z.lost and (g.joint&~g.truth).sum()==z.cleared
        clear=(g.veto&~g.truth).sum()
        oracle=g.oracle.sum()
        out.append([*k,clear,(g.truth&g.veto).sum(),(g.veto&g['first']).sum(),(z.fp+z.added-clear)/z.n,
                   oracle,(z.fp+z.added-oracle)/z.n])
    t=pd.DataFrame(out,columns='group seed dirty cleared lost first_lost rate hindsight_cleared hindsight_rate'.split())
    t.to_csv(r/'exp145_transfer.csv',index=False)
    print(t[['cleared','lost','first_lost']].sum())
    print(t.rate.max(),(t.rate<=.01).sum(),(t.hindsight_rate<=.01).sum())
    print(t[t.hindsight_rate>.01].to_string(index=False))
if __name__=='__main__':
    run(Path(sys.argv[1]))

