"""Run after exp136_prepare.py with its output directory as argument."""
from exp135 import np,pd,r,Clf,threadpool_limits
from pathlib import Path
import sys

def run(folder):
    files=sorted(folder.glob('13100?_m*.npy'))
    assert len(files)==6
    a=np.vstack([np.load(f,mmap_mode='r') for f in files])
    fit,cal,test=[a[:,1]==i for i in range(3)]
    assert [len(np.unique(a[m,0])) for m in (fit,cal,test)]==[71,71,707]
    raw=a[:,4]
    alt=a[:,5]
    y=a[:,2].astype(bool)
    dirty=a[:,3]>0
    original=raw>0
    assert (test&dirty).sum()==2956086 and (test&~dirty).sum()==209765
    rng=np.random.default_rng(136)
    jitter=rng.random(len(a))*1e-10
    silent=~original
    rows=[]
    effects={}
    thresholds=[]
    ids,ix=np.unique(a[test,0],return_inverse=True)
    ix=ix.ravel()
    def evaluate(name,s):
        # Tie breaker independent of outcomes and shared across methods.
        s=s+jitter
        for mode,src in [('fixed',cal),('matched',test)]:
            neg=src&dirty&~y
            budget=int(neg.sum()*.01)-int((neg&original).sum())
            pool=s[neg&silent]
            threshold=np.partition(pool,-budget-1)[-budget-1] if budget>0 else np.inf
            thresholds.append([mode,name,budget,threshold])
            out=original|(s>threshold)
            assert not (original&~out).any()
            if mode=='matched':
                assert budget>0 and (out&neg).sum()==int(neg.sum()*.01)
            for sample,g in [('corrupted',dirty),('unaltered',~dirty),('drift',a[:,3]==2),('intermittent',a[:,3]==3),('bias',a[:,3]==1)]:
                m=test&g
                pos=m&y
                n=m&~y
                rows.append([mode,name,sample,pos.sum(),n.sum(),(pos&out).sum(),(n&out).sum(),
                             (pos&out&silent).sum(),(n&out&silent).sum(),(pos&original&~out).sum()])
            effects[mode,name]=np.bincount(ix,weights=(dirty&y&out)[test],minlength=len(ids))
    evaluate('original_margin',raw)
    evaluate('excluded_margin',alt)
    evaluate('either',np.maximum(raw,alt))
    evaluate('average',(raw+alt)/2)
    evaluate('detector_weighted',raw+(alt-raw)/(1+np.exp(-a[:,6])))
    for name,cols in [('stack',[4,5]),('without_detector',[4,5,7,8,10]),('combined',[4,5,7,8,10,6])]:
        tr=fit&silent
        model=Clf(max_iter=80,max_leaf_nodes=9,min_samples_leaf=100,l2_regularization=4,early_stopping=False,random_state=136).fit(a[tr][:,cols],y[tr])
        scores=np.empty(len(a))
        for start in range(0,len(a),100000):
            batch=a[start:start+100000]
            scores[start:start+len(batch)]=model.decision_function(batch[:,cols])
        evaluate(name,scores)
    report=pd.DataFrame(rows,columns='mode method sample positive negative tp fp rescued added lost'.split())
    report.to_csv(r/'exp136_results.csv',index=False)
    pd.DataFrame(thresholds,columns='mode method remaining_budget cutoff'.split()).to_csv(r/'exp136_thresholds.csv',index=False)
    print(report[report['sample']=='corrupted'].to_string(index=False))
    w=np.hstack([rng.multinomial(n,np.ones(n)/n,10000) for n in [100,259,100,248]])
    pairs=[]
    for (mode,method),v in effects.items():
        if method=='combined': continue
        delta=effects[mode,'combined']-v
        pairs.append([mode,method,delta.sum(),*np.percentile(w@delta,[2.5,97.5]),*np.percentile(w@delta,[.025*100/7,100-.025*100/7])])
    contrasts=pd.DataFrame(pairs,columns='mode control delta lo hi adjusted_lo adjusted_hi'.split())
    print(contrasts.to_string(index=False))
    contrasts.to_csv(r/'exp136_pairs.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))

