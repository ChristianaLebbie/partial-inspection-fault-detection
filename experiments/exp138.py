"""Frozen PHM08 test. Arguments: Exp136 cache, complete cache, prefix cache."""
from exp135 import np,pd,r,Clf,threadpool_limits
from pathlib import Path
from scipy.stats import beta
import sys

def files(folder):
    paths=sorted(Path(folder).glob('13100?_m*.npy'))
    assert len(paths)==6
    return paths

def evaluate():
    train=[]
    for file in files(sys.argv[1]):
        a=np.load(file)
        train.append(a[(a[:,1]==0)&(a[:,4]<=0)])
    tr=np.vstack(train)
    assert len(np.unique(tr[:,0]))==71
    cols=[4,5,7,8,10,6]
    h=Clf(max_iter=80,max_leaf_nodes=9,min_samples_leaf=100,l2_regularization=4,early_stopping=False,random_state=136).fit(tr[:,cols],tr[:,2].astype(bool))
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    cutoff=pd.read_csv(r/'exp137_cuts.csv').set_index('method').loc['buffered','extra_cut']
    assert abs(cutoff-.14549199128840282)<1e-12
    rows=[]
    bands=[]
    histories=np.loadtxt(r.parent/'data/exp96_mirror.txt')
    ends=pd.Series(histories[:,1]).groupby(histories[:,0].astype(int)+200000).max()
    for cohort,folder in zip(['complete','prefix'],sys.argv[2:]):
        blocks=[]
        for file in files(folder):
            seed,target=file.stem.split('_')
            x=np.load(file)
            blocks.append(np.c_[x,x[:,6]>lim.loc[(int(seed),target)],np.full(len(x),int(seed))])
        a=np.vstack(blocks)
        u=a[:,0].astype(int)
        truth=a[:,2].astype(bool)
        assert cohort=='complete' or not truth.any()
        keep=a[:,4]>0
        omit=a[:,5]>0
        repl=a[:,11]>0
        intact=a[:,12]>0
        flag=a[:,13]>0
        risk=h.decision_function(a[:,cols])
        rules={'retain':keep,'exclude':omit,'replace':repl,'flag_exclude':np.where(flag,omit,keep),
               'flag_replace':np.where(flag,repl,keep),'guard_exclude':keep|(flag&omit),
               'guard_replace':keep|(flag&repl),'frozen137':keep|(risk>cutoff)}
        if cohort=='complete':
            life=ends.loc[u].to_numpy()-a[:,1]
            assert np.array_equal(life<=30,truth)
            for label,window in [('31-45',(life>30)&(life<=45)),('46-100',(life>45)&(life<=100)),('101+',life>100)]:
                for condition,m in [('unaltered',a[:,3]==0),('corrupted',a[:,3]>0)]:
                    k=window&m
                    bands.append([condition,label,k.sum(),keep[k].sum(),rules['frozen137'][k].sum()])
        rng=np.random.default_rng(138)
        for condition,mask in [('unaltered',a[:,3]==0),('corrupted',a[:,3]>0)]:
            pos=mask&truth
            neg=mask&~truth
            candidates=pd.DataFrame({'id':u,'draw':rng.random(len(u))})
            pick=candidates[neg].groupby('id').draw.idxmin().to_numpy()
            # First baseline true alarm per engine, schedule and target on intact trajectories.
            first=np.array([],dtype=int)
            if condition=='unaltered' and pos.any():
                df=pd.DataFrame(a[:,[0,1,10,14]],columns=['engine','cycle','target','seed'])
                first=df[pos&keep].groupby(['engine','target','seed']).cycle.idxmin().to_numpy()
            for name,out in rules.items():
                k=int(out[pick].sum())
                n=len(pick)
                upper=beta.ppf(.95,k+1,n-k) if k<n else 1
                rows.append([cohort,condition,name,pos.sum(),neg.sum(),(pos&out).sum(),(neg&out).sum(),
                    (pos&out&~keep).sum(),(pos&keep&~out).sum(),(pos&keep&intact&~out).sum(),
                    (neg&out&~keep).sum(),(neg&keep&~out).sum(),len(first),(~out[first]).sum(),n,k,upper])
    d=pd.DataFrame(rows,columns='cohort condition method positives negatives tp fp recovered lost intact_lost added cleared first first_lost engines probe_fp upper95'.split())
    print(d.query("method=='frozen137'").to_string(index=False))
    pd.DataFrame(bands,columns='condition remaining_cycles negatives original_fp frozen_fp'.split()).to_csv(r/'exp138_timing.csv',index=False)
    d.to_csv(r/'exp138_results.csv',index=False)
if __name__=='__main__':
    assert len(sys.argv)==4
    with threadpool_limits(limits=1):
        evaluate()

