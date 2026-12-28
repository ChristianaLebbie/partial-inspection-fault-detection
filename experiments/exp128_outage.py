"""Exploratory follow-up after zero natural triggers. No refitting on test cases."""
from exp128 import read,score,np,pd,ap,threadpool_limits

def run():
    case,y,x=read()
    tr=case<=8
    target=np.flatnonzero(~tr)
    cut=np.random.default_rng(12899).choice(target,len(target)//4,replace=False)
    x[cut,:,:2]=np.log(1e-10)
    scores=[]
    rows=[]
    for seed in range(1280,1283):
        v,flags,runs=score(x,y,tr,seed)
        scores.append(v)
        names=['routed','equal','fixed','equal_bonus','fixed_bonus','regular_bonus','switch_only','regular']
        rows.append(dict(seed=seed,affected=runs,flags=flags,**dict(zip(names,[ap(y[~tr],t) for t in v]))))
    d=pd.DataFrame(rows)
    d.to_csv('results/exp128_outage.csv',index=False)
    print(d.mean())
    m=pd.read_csv('results/exp128_masks.csv')
    assert m['flags'].sum()==0 and (m.routed==m.regular).all()
    print(m.mean())
    for row in pd.read_csv('results/exp128_summary.csv').itertuples():
        assert np.isclose((m.routed-m[row.control]).mean(),row.gain)
        assert row.holm>=row.p and row.holm<=1
    assert np.allclose(m.regular,d.regular) == False
    a=np.stack(scores,axis=1)
    labels=y[~tr]
    swaps=(np.arange(256)[:,None]>>(case[~tr]-9))%2
    res=[]
    for j in (1,2,7,0):
        null=np.array([sum(ap(labels,np.where(w,q,p))-ap(labels,np.where(w,p,q))
                   for p,q in zip(a[6],a[j]))/3 for w in swaps])
        assert np.isclose(null[0],(d.switch_only-d[names[j]]).mean())
        assert np.allclose(null,-null[::-1])
        res.append(dict(control=names[j],gain=null[0],p_two=np.mean(abs(null)>=abs(null[0])-1e-12)))
    stats=pd.DataFrame(res).sort_values('p_two')
    stats['holm']=np.minimum(1,np.maximum.accumulate(stats.p_two.to_numpy()*np.arange(4,0,-1)))
    print(stats)
    stats.to_csv('results/exp128_exploratory.csv',index=False)
    print('Checks passed')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
