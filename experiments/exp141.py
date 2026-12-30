"""Exploratory engine-level calibration. No retuning on held-out decisions."""
from exp139 import np,pd,r,files,sys,policies
from scipy.stats import beta

def run(paths):
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    chunks=[]
    for label,path in zip(['complete','new_schedule','fresh_schedule'],paths):
        for f in files(path):
            seed,target=f.stem.split('_')
            x=np.load(f)
            old=x[:,4]>0
            guard=policies(x,lim.loc[int(seed),target])['agreement3']
            first=np.zeros(len(x),bool)
            eligible=np.flatnonzero(old&(x[:,2]==1)&(x[:,3]==0))
            first[eligible[np.unique(x[eligible,0],return_index=True)[1]]]=True
            # Fixed continuous version of the Experiment 139 rule.
            keys,idx,inv=np.unique(x[:,:2],axis=0,return_index=True,return_inverse=True)
            u,t=keys.T
            v=np.minimum(x[idx,5],x[idx,11])
            consensus=v.copy()
            for j in (1,2):
                valid=(np.arange(len(u))>=j)&(np.roll(u,j)==u)&(t-np.roll(t,j)<=12)
                consensus=np.minimum(consensus,np.where(valid,np.roll(v,j),-np.inf))
            score=np.maximum(x[:,4],np.minimum(x[:,6]-lim.loc[int(seed),target],consensus[inv.ravel()]))
            assert np.array_equal(score>0,guard)
            chunks.append(pd.DataFrame(dict(u=x[:,0].astype(int),schedule=label+'_'+seed,dirty=x[:,3]>0,
                   y=x[:,2]>0,old=old,first=first,score=score)))
    d=pd.concat(chunks,ignore_index=True)
    maxima=d[~d.y].groupby('u').score.max()
    assert len(maxima)==218 and len(d.u.unique())==218
    # Leave one whole engine out. Use strict > to handle ties conservatively.
    k=int(.01*len(maxima))
    cut=maxima.apply(lambda z:0.).copy()
    for u in maxima.index:
        cut.loc[u]=maxima.drop(u).nlargest(k).min()
    per=d.u.map(cut)
    # Conformal risk control: per-engine worst schedule/condition FP fraction.
    # Nonnegative threshold only. Weight each engine equally.
    negatives=d[~d.y].copy()
    group=negatives.groupby(['u','schedule','dirty'])
    assert group.ngroups==218*18
    negatives['den']=group.score.transform('size')
    e=negatives[negatives.score>0].sort_values('score',ascending=False).copy()
    e['fraction']=(e.groupby(['u','schedule','dirty']).cumcount()+1)/e.den
    e['worst']=e.groupby('u').fraction.cummax()
    inc=e.groupby('u').worst.diff().fillna(e.worst).to_numpy()
    def crc(u=None):
        n=218 if u is None else 217
        risk=np.cumsum(inc*(e.u.to_numpy()!=u))
        cross=np.flatnonzero(risk+1>.01*(n+1))
        return e.score.iloc[cross[0]] if len(cross) else 0.
    percrc=d.u.map({u:crc(u) for u in maxima.index})
    threshold_crc=crc()
    loss=negatives.assign(hit=negatives.score>threshold_crc).groupby(['u','schedule','dirty']).hit.mean().groupby(level=0).max()
    assert (loss.sum()+1)/219<=.01+1e-12
    print('CRC',threshold_crc,(loss.sum()+1)/219)
    outcomes=[]
    for method,out in [('guard',d.score>0),('rank',d.score>per),('crc',d.score>percrc),('crc_protected',d.old|(d.score>percrc)),('rank_protected',d.old|(d.score>per))]:
        frame=pd.DataFrame(dict(positive=d.y,negative=~d.y,tp=d.y&out,fp=~d.y&out,
             lost=d.old&d.y&~out,recovered=~d.old&d.y&out,first=d.first,first_lost=d.first&~out))
        table=frame.groupby([d.schedule,d.dirty]).sum().reset_index()
        table['method']=method
        outcomes.append(table)
        print(method,'engines with any false alarm',d.u[frame.fp].nunique(),'pass',sum(table.fp<=table.negative*.01))
        print(frame.sum().to_dict())
        print('per-engine positives retained',d.u[frame.tp].nunique())
    pd.concat(outcomes).to_csv(r/'exp141_schedule.csv',index=False)
    threshold=maxima.nlargest(2).min()
    print('future reference',threshold,'old baseline FP engines',d.u[d.old&~d.y].nunique())
    pd.DataFrame([dict(crc_cut=threshold_crc,crc_adjusted=(loss.sum()+1)/219,n=len(maxima),rank=k,full_cut=threshold,marginal=k/(len(maxima)+1),
        upper95=beta.ppf(.95,k,len(maxima)+1-k),original_fp_engines=d.u[d.old&~d.y].nunique())]).to_csv(r/'exp141_bound.csv',index=False)
if __name__=='__main__':
    assert len(sys.argv)==4
    run(sys.argv[1:])
