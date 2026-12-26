"""Aggregate evaluation of Experiment 84. Exploratory reused cohort."""
from exp75 import np,pd,root,rank,upper
from scipy.stats import binomtest
r=root/'results'
cache=r/'predictions'
with np.load(cache/'exp81_local.npz') as z:
    cal,neg,pos=(z[k] for k in ['cal','neg','pos'])
    scores={k:z[k] for k in ['exp79','current','context']}
with np.load(cache/'exp82_local.npz') as z:
    scores['truck']=z['truck']
with np.load(cache/'exp83_local.npz') as z:
    scores['oldrich']=z['rich']
    prior=z['repeat']
with np.load(cache/'exp84_local.npz') as z:
    for k in ['matched','diagnostic','repeat']:
        scores[k]=z[k]
active=scores['exp79'][:,0,0]>=0
assert active.sum()==14130 and active[cal|neg|pos].all()
for s in scores.values():
    assert s.shape==(23550,2,4) and np.isfinite(s).all()
    assert (s[active,:,0]>=0).all() and (s[~active]<0).all()
    assert (s[:,:,3]<=s[:,:,2]).all()
def cutoff(s,pool=cal,k=None):
    if k is None:
        k=rank(pool.sum(),.01,.05)
    return np.sort(s[pool,:,0].max(1))[-1-k]
flags={}
counts={}
def register(name,s,pool=cal):
    cut=cutoff(s,pool)
    flags[name]=s>cut
    counts[name]=(cut,int(pool.sum()),int((s[pool,:,0].max(1)>cut).sum()))
for name,s in scores.items():
    register(name,s)
flags['exp80']=flags['exp79']|flags['context']
flags['exp81']=flags['exp80']|(scores['current']>cutoff(scores['current'],k=30))
flags['exp82']=flags['exp81']|(scores['truck']>cutoff(scores['truck'],k=10))
flags['exp83']=flags['exp82']|(prior>cutoff(prior,k=10))
# Transfer the calibration scale using only a pilot of negative trucks.
pilot=np.zeros(len(cal),bool)
pilot[np.random.default_rng(83001).choice(np.flatnonzero(cal),1200,replace=False)]=True
reserve=cal&~pilot
assert not (reserve&pilot).any()
scaled={key:s/np.quantile(s[pilot,:,0].max(1),.99,method='higher') for key,s in scores.items()}
for name,keys in [('ranks',['diagnostic','repeat']),('trees_rank',['exp79','context','diagnostic']),
                  ('all',['exp79','context','diagnostic','repeat','truck','matched'])]:
    register(name,np.maximum.reduce([scaled[k] for k in keys]),reserve)
# Diagnostic nested add-ons do not inherit the threshold theorem.
for name in ['matched','diagnostic','repeat']:
    for k in [10,30]:
        flags[name+str(k)]=flags['exp82']|(scores[name]>cutoff(scores[name],k=k))
rows=[]
pairs=[]
refs=['exp83','oldrich','matched']
for name,flag in flags.items():
    for j,scope in enumerate(['random','phase','either']):
        a=flag[:,j] if j<2 else flag.any(1)
        fp=int(a[neg,0].sum())
        cut,ncal,calfp=counts.get(name,(None,None,None))
        rows.append(dict(model=name,scope=scope,shared=name in counts,threshold=cut,n_cal=ncal,
            cal_fp=calfp,negative=neg.sum(),positive=pos.sum(),early=a[pos,2].sum(),
            lead6=a[pos,3].sum(),fp=fp,upper95=upper(fp,int(neg.sum()))))
        for ref in refs:
            if name==ref: continue
            b=flags[ref][:,j] if j<2 else flags[ref].any(1)
            for metric,ix,col in [('early',pos,2),('lead6',pos,3),('false',neg,0)]:
                left,right=a[ix,col],b[ix,col]
                win,lose=int((left&~right).sum()),int((right&~left).sum())
                pairs.append(dict(model=name,reference=ref,scope=scope,metric=metric,
                    gained=win,lost=lose,both=(left&right).sum(),neither=(~left&~right).sum(),
                    p=binomtest(win,win+lose).pvalue if win+lose else 1.))
pd.DataFrame(rows).to_csv(r/'exp84_results.csv',index=False)
pd.DataFrame(pairs).to_csv(r/'exp84_pairs.csv',index=False)
