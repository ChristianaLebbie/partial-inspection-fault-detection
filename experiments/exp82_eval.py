"""Evaluate a fixed-model calibration and clearly separate extra alarm diagnostics."""
from exp75 import rank,upper,root,np,pd
from scipy.stats import binomtest
out=root/'results'
cache=out/'predictions'
with np.load(cache/'exp81_local.npz') as d:
    cal,neg,pos=[d[k] for k in ['cal','neg','pos']]
    s={k:d[k] for k in ['exp79','context','current']}
assert (cal.sum(),neg.sum(),pos.sum())==(6346,6401,664)
with np.load(cache/'exp82_local.npz') as d:
    for key in ['visits','truck']:
        s[key]=d[key]
with np.load(cache/'exp82_full.npz') as d:
    for key in ['visits','truck']:
        s['full_'+key]=d[key]
# The same split and sorted vehicle ID order are used in both runs.
observed=s['exp79'][:,0,0]>=0
assert observed.sum()==14130 and observed[cal|neg|pos].all()
for score in s.values():
    assert score.shape==(23550,2,4) and np.isfinite(score).all()
    assert (score[observed,:,0]>=0).all() and (score[~observed]<0).all()
    assert np.all(score[:,:,3]<=score[:,:,2]) and np.all(score[:,:,2]<=score[:,:,1])
# Maximum over visits commutes with a maximum over scoring functions.
s['joint_gru']=np.maximum(s['truck'],s['visits'])
s['joint_tree']=np.maximum(s['exp79'],s['truck'])
s['joint_all']=np.maximum(s['joint_gru'],s['exp79'])
def cutoff(scores,k):
    return np.sort(scores[cal,:,0].max(1))[-1-k]
k=rank(cal.sum(),.01,.05)
flags={key:x>cutoff(x,k) for key,x in s.items()}
flags['exp80']=flags['exp79']|flags['context']
flags['exp81']=flags['exp80']|(s['current']>cutoff(s['current'],30))
for key in ['truck','visits']:
    for r in [10,30,50]:
        flags['add_'+key+str(r)]=flags['exp81']|(s[key]>cutoff(s[key],r))
paths=['random','time_phase','either']
def one(a,j):
    return a[:,j] if j<2 else a.any(1)
rows=[]
pairs=[]
refs=['exp81','exp80','visits']
for name,a in flags.items():
    for j,scope in enumerate(paths):
        d=one(a,j)
        fp=int(d[neg,0].sum())
        rows.append(dict(model=name,scope=scope,joint_calibration=name in s,
             cut=cutoff(s[name],k) if name in s else None,cal_fp=d[cal,0].sum(),
             n_pos=pos.sum(),n_neg=neg.sum(),tp=d[pos,2].sum(),lead6=d[pos,3].sum(),
             fp=fp,upper95=upper(fp,neg.sum())))
        for ref in refs+(['full_visits','truck'] if name=='full_truck' else []):
            if name==ref: continue
            b=one(flags[ref],j)
            for label,index,ix in [('early',2,pos),('lead6',3,pos),('false',0,neg)]:
                left=d[ix,index]
                right=b[ix,index]
                wins=int((left&~right).sum())
                losses=int((~left&right).sum())
                pairs.append(dict(model=name,scope=scope,reference=ref,metric=label,
                    gained=wins,lost=losses,both=sum(left&right),neither=sum(~left&~right),
                    p=binomtest(wins,wins+losses).pvalue if wins+losses else 1))
d=pd.DataFrame(rows)
d.to_csv(out/'exp82_results.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'exp82_pairs.csv',index=False)
print(d.query("scope=='either'").to_string(index=False))
