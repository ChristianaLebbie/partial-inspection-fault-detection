"""Evaluate joint rules separately from uncalibrated alarm unions."""
from exp75 import rank,upper,root,np,pd
from scipy.stats import binomtest

def evaluate(scores,cal,neg,pos,out):
    assert (cal.sum(),neg.sum(),pos.sum())==(6346,6401,664)
    assert not ((neg&pos)|(neg&cal)|(pos&cal)).any()
    assert all(np.isfinite(x).all() and (x[cal|pos|neg,:,0]>=0).all() for x in scores.values())
    k=rank(cal.sum(),.01,.05)
    cuts={key:np.sort(x[cal,:,0].max(1))[-1-k] for key,x in scores.items()}
    flags={key:x>cuts[key] for key,x in scores.items()}
    # Reference is Experiment 80's post hoc union of two separately calibrated alarms.
    for key,second in [('exp80','context'),('add_complete','complete'),('add_weighted','weighted')]:
        flags[key]=flags['exp79']|flags[second]
    rows=[]
    pairs=[]
    paths=['random','time_phase','either']
    for key,alerts in flags.items():
        for j,scope in enumerate(paths):
            a=alerts[:,j,:] if j<2 else alerts.any(1)
            fp=int(a[neg,0].sum())
            rows.append(dict(model=key,scope=scope,shared=key in cuts,cutoff=cuts.get(key),
                n_cal=cal.sum(),cal_fp=a[cal,0].sum(),negatives=neg.sum(),fp=fp,
                upper95=upper(fp,neg.sum()),positives=pos.sum(),tp=a[pos,1].sum(),
                strictly_before=a[pos,2].sum(),lead6=a[pos,3].sum()))
            if key in ('exp80','exp79','context','current','history'): continue
            for ref in ['exp80','exp79','context']:
                b=flags[ref][:,j,:] if j<2 else flags[ref].any(1)
                for m,ix,cohort in [('early',2,pos),('lead6',3,pos),('false',0,neg)]:
                    left,right=a[cohort,ix],b[cohort,ix]
                    wins=int((left&~right).sum())
                    losses=int((right&~left).sum())
                    pairs.append(dict(model=key,reference=ref,scope=scope,metric=m,
                        candidate_only=wins,reference_only=losses,both=(left&right).sum(),
                        neither=(~left&~right).sum(),
                        p=binomtest(wins,wins+losses).pvalue if wins+losses else 1))
    pd.DataFrame(rows).to_csv(out/'exp81_results.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'exp81_pairs.csv',index=False)
    print(pd.DataFrame(rows).query("scope=='either'").to_string(index=False))

if __name__=='__main__':
    out=root/'results'
    with np.load(out/'predictions'/'exp81_local.npz') as z:
        evaluate({k:z[k] for k in z.files if k not in ['cal','neg','pos']},
                 z['cal'],z['neg'],z['pos'],out)
