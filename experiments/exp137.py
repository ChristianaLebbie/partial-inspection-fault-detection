"""Engine-disjoint recalibration of protected warnings. Input from exp136_prepare.py."""
from exp135 import np,pd,r,Clf,threadpool_limits
from pathlib import Path
import sys
from scipy.stats import beta

def run(folder):
    files=sorted(folder.glob('13100?_m*.npy'))
    assert len(files)==6
    a=np.vstack([np.load(f,mmap_mode='r') for f in files])
    fit,dev,external=[a[:,1]==i for i in range(3)]
    u=a[:,0].astype(int)
    rng=np.random.default_rng(137)
    ids=rng.permutation(np.unique(u[external]))
    assert len(ids)==707
    cal=np.isin(u,ids[:400])
    audit=np.isin(u,ids[400:])
    assert not (cal&audit).any() and np.array_equal(cal|audit,external)
    raw=a[:,4]
    y=a[:,2].astype(bool)
    dirty=a[:,3]>0
    old=raw>0
    rows=[]
    cuts=[]
    # One uniform negative decision per engine from the replay mixture.
    neg=pd.DataFrame({'id':u,'random':rng.random(len(u))})
    picked=neg[external&~y].groupby('id').random.idxmin().reindex(ids).to_numpy()
    assert len(picked)==707 and np.isfinite(picked).all()
    def cutoff(s,mask,budget):
        pool=s[mask]
        return np.partition(pool,-budget-1)[-budget-1] if budget>=0 else np.inf
    def record(method,out):
        for group,m in [('development',dev),('recalibration',cal),('audit',audit)]:
            for sample,k in [('corrupted',dirty),('unaltered',~dirty)]:
                pos=m&k&y
                n=m&k&~y
                rows.append([method,group,sample,pos.sum(),n.sum(),(pos&out).sum(),(n&out).sum(),
                     (pos&out&~old).sum(),(pos&old&~out).sum(),(n&out&~old).sum(),(n&old&~out).sum(),
                     len(np.unique(u[pos&old&~out]))])
        j=picked[400:]
        hits=out[j].sum()
        probes.append([method,len(j),hits,beta.ppf(.95,hits+1,len(j)-hits) if hits<len(j) else 1])
    probes=[]
    pooled=[]
    record('original',old)
    def reserve(name,s,m,protect,rate=.01):
        masks=[m&~y&k for k in (dirty,~dirty)]
        first=0 if protect else max(0,max(cutoff(raw,n,int(.008*n.sum())) for n in masks))
        keep=raw>first
        budgets=[int(rate*n.sum())-(n&keep).sum() for n in masks]
        second=max(cutoff(s,n&~keep,b) for n,b in zip(masks,budgets))
        out=keep|(s>second)
        if protect: assert not (old&~out).any()
        cuts.append([name,first,second,*budgets])
        record(name,out)
    reserve('margin_only',raw,cal,True)
    for name,cols in [('stack',[4,5]),('without_detector',[4,5,7,8,10]),('combined',[4,5,7,8,10,6])]:
        tr=fit&~old
        model=Clf(max_iter=80,max_leaf_nodes=9,min_samples_leaf=100,l2_regularization=4,early_stopping=False,random_state=136).fit(a[tr][:,cols],y[tr])
        s=np.empty(len(a))
        for start in range(0,len(a),100000):
            batch=a[start:start+100000]
            s[start:start+len(batch)]=model.decision_function(batch[:,cols])
        reserve(name,s,cal,True)
        if name=='combined':
            reserve('buffered',s,cal,True,.005)
            # Exploratory pooled tolerance analysis. Original alarms outrank any new score.
            from scipy.stats import binom
            failures=max(k for k in range(10) if binom.cdf(k,len(ids),.01)<=.05)
            baseline=int(old[picked].sum())
            print('pooled',failures,baseline,binom.cdf(failures,len(ids),.01))
            if baseline<=failures:
                pool=s[picked[~old[picked]]]
                limit=np.sort(pool)[-(failures-baseline)-1]
                full=old|(s>limit)
                for condition,mask in [('corrupted',dirty),('unaltered',~dirty)]:
                    n=external&mask&~y
                    pos=external&mask&y
                    pooled.append([condition,limit,failures,baseline,binom.cdf(failures,len(ids),.01),n.sum(),(full&n).sum(),(full&pos&~old).sum(),(old&pos&~full).sum()])
            reserve('development_guard',s,dev,True)
            reserve('development_80_20',s,dev,False)
            # One-sided nonparametric tolerance rule. If even one sampled baseline
            # alarm occurs, the max-score threshold cannot certify the guard.
            j=picked[:400]
            if old[j].any():
                print('Max rule infeasible with guard:',old[j].sum(),flush=True)
            else:
                bound=s[j].max()
                record('max_guard',old|(s>bound))
                cuts.append(['max_guard',0,bound,0,0])
    t=pd.DataFrame(rows,columns='method group sample positives negatives tp fp recovered lost added cleared engines_lost'.split())
    t.to_csv(r/'exp137_rates.csv',index=False)
    pd.DataFrame(cuts,columns='method original_cut extra_cut budget_corrupted budget_unaltered'.split()).to_csv(r/'exp137_cuts.csv',index=False)
    pd.DataFrame(probes,columns='method engines false_alarms upper95'.split()).to_csv(r/'exp137_probe.csv',index=False)
    pd.DataFrame(pooled,columns='sample cutoff allowed baseline violation_bound negatives fp recovered lost'.split()).to_csv(r/'exp137_pooled.csv',index=False)
    print(t.query("group=='audit'").to_string(index=False))
    print(cuts,probes)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))

