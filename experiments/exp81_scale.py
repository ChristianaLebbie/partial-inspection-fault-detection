"""Exploratory tail normalization and separately thresholded union diagnostics."""
from exp75 import root,rank,upper,np,pd
from scipy.stats import binomtest
out=root/'results'
with np.load(out/'predictions'/'exp81_local.npz') as z:
    cal,neg,pos=[z[k] for k in ('cal','neg','pos')]
    s={k:z[k] for k in ['current','history','exp79','context','weighted','complete']}
def cut(a,subset):
    return np.sort(a[subset,:,0].max(1))[-1-rank(subset.sum(),.01,.05)]
alarms={k:v>cut(v,cal) for k,v in s.items()}
baseline=alarms['exp79']|alarms['context']
pilot=np.zeros(len(cal),bool)
pilot[np.random.default_rng(81001).choice(np.flatnonzero(cal),1200,replace=False)]=True
rest=cal&~pilot
assert not (pilot&rest).any() and rest.sum()==5146
# 99th percentile scaling uses pilot negatives only.
norm={k:v/np.quantile(v[pilot,:,0].max(1),.99,method='higher') for k,v in s.items()}
rows=[]
def report(label,a,shared):
    early=a[pos,:,2].any(1)
    ref=baseline[pos,:,2].any(1)
    gain=int((early&~ref).sum())
    loss=int((ref&~early).sum())
    fp=int(a[neg,:,0].any(1).sum())
    rows.append(dict(rule=label,shared=shared,random=a[pos,0,2].sum(),phase=a[pos,1,2].sum(),
        early=early.sum(),gain=gain,loss=loss,lead6=a[pos,:,3].any(1).sum(),fp=fp,
        fpr=fp/neg.sum(),upper95=upper(fp,neg.sum()),sensitivity=early.mean(),
        p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.))
report('exp80',baseline,False)
for label,keys in [('pair',['exp79','context']),('trio',['current','history','context']),
                   ('all',['current','history','context','weighted','complete'])]:
    a=np.maximum.reduce([norm[k] for k in keys])
    report(label,a>cut(a,rest),True)
# Compare supplementary alarms transparently, without attributing joint calibration.
for label,keys in [('extra_current',['current']),('extra_history',['history']),
                   ('extra_weighted',['weighted']),('extra_complete',['complete']),
                   ('extra_both',['weighted','complete'])]:
    report(label,baseline|np.logical_or.reduce([alarms[k] for k in keys]),False)
d=pd.DataFrame(rows)
assert d.iloc[0].early==31 and d.iloc[0].fp==40
assert (d.early==31+d.gain-d.loss).all()
d['upper22']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/22).high for x in d.fp]
d['bonf17']=np.minimum(1,d.p*17)
d.to_csv(out/'exp81_scale.csv',index=False)
print(d.round(5).to_string(index=False))

# Post hoc sensitivity to stricter additional alarms. No risk guarantee for union.
for key in ['current','weighted','complete']:
    for k in [0,5,10,20,30]:
        t=np.sort(s[key][cal,:,0].max(1))[-1-k]
        report(key+'_'+str(k),baseline|(s[key]>t),False)
all_rules=pd.DataFrame(rows)
all_rules['upper37']=[binomtest(int(x),6401,alternative='less').proportion_ci(1-.05/37).high for x in all_rules.fp]
all_rules['bonf32']=np.minimum(1,all_rules.p*32)
assert (all_rules.early==31+all_rules.gain-all_rules.loss).all()
all_rules.to_csv(out/'exp81_supplements.csv',index=False)
print(all_rules.query('early>31 and fpr<=.01').round(6).to_string(index=False))
