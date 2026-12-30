"""Post hoc shadow audit only. Never changes protected warnings."""
from exp139 import np,pd,r,files,sys
def audit(folder):
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    counts=[]
    for file in files(folder):
        seed,target=file.stem.split('_')
        x=np.load(file)
        keys,idx,inv=np.unique(x[:,:2],axis=0,return_index=True,return_inverse=True)
        u,t=keys.T
        flag=x[:,6]>lim.loc[int(seed),target]
        for margin in (0,1,2,3,4,5):
            low=np.maximum(x[idx,5],x[idx,11]) < -margin
            stable=low.copy()
            for h in (1,2):
                stable &= (np.arange(len(u))>=h)&(np.roll(u,h)==u)&(t-np.roll(t,h)<=12)&np.roll(low,h)
            veto=(x[:,4]>0)&flag&stable[inv.ravel()]
            for cond,mask in [('corrupted',x[:,3]>0),('unaltered',x[:,3]==0)]:
                y=x[:,2]>0
                counts.append([cond,margin,(veto&mask&~y).sum(),(veto&mask&y).sum(),(veto&mask&y&(x[:,12]>0)).sum()])
    return pd.DataFrame(counts,columns='condition margin cleared lost correct_before'.split()).groupby(['condition','margin']).sum()
if __name__=='__main__':
    t=pd.concat([audit(f) for f in sys.argv[1:]],keys=['complete','new_schedule'],names=['cohort'])
    print(t)
    t.to_csv(r/'exp139_shadow.csv')

