"""Verify saved Experiment 57 runs independently. Never change training outputs."""
import os,sys,csv
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'experiments')]
from verify_exp57_summary import ROOT,read,scores,mean
from pfi.data import load_ai4i,load_cmapss
from pfi.data_scania import load_scania
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
import numpy as np

methods={'SELECT','IA_CH','IA_CHS','AVG_CHS','STACK_CHS','expert_C','expert_H','expert_S'}
summary=[]
for name in ['ai4i','fd001','fd002','fd003','fd004','scania']:
    n=10 if name=='ai4i' else 3
    stem='exp57_'+name
    files=[ROOT/(stem+'.csv')]+sorted(ROOT.glob(stem+'_seed[0-9]*.csv'))
    tables={}
    for path in files:
        if not path.exists():continue
        for row in read(path):
            s=int(row['seed'])
            assert row['data']==name and 0<=s<n and row['method'] in methods
            tables.setdefault(s,{})[row['method']]=row
    if not tables:
        print(name,'waiting for first seed')
        continue
    ds=load_ai4i() if name=='ai4i' else load_scania(100_000,24) if name=='scania' else load_cmapss(name.upper())
    y=ds.y
    for s,table in tables.items():
        assert set(table)==methods
        pred={}
        chosen=table['SELECT']['chosen'].split('|')
        assert len(chosen)==5 and set(chosen)<={'IA_CH','IA_CHS'}
        for m,r in table.items():
            with np.load(ROOT/'predictions'/f'{stem}_{m}_s{s}.npz') as z:
                p,a=z['p'],z['alarm']
                assert list(z['chosen'])==chosen
            assert p.shape==a.shape==y.shape and a.dtype==bool and np.isfinite(p).all()
            # AVG_CHS stores the mean logit, not a probability.
            assert m=='AVG_CHS' or ((p>=0)&(p<=1)).all()
            actual=[average_precision_score(y,p),a[y==1].mean(),100*a[y==0].mean()]
            expected=[float(r[k]) for k in ['PR_AUC','recall_all','FA_realised_per100']]
            assert np.allclose(actual,expected,atol=1e-10,rtol=0),(name,s,m,actual,expected)
            pred[m]=(p,a)
        for k,(_,test) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=s).split(y,y,ds.unit)):
            for j in range(2):
                assert np.array_equal(pred['SELECT'][j][test],pred[chosen[k]][j][test]),(name,s,k)
    print(name,len(tables),'of',n,'verified',flush=True)
    if len(tables)==n and files[0].exists():
        a,b=[mean(scores(i,name,n)) for i in (52,57)]
        summary.append(dict(dataset=name,seeds=n,exp52_mean_SELECT_PR_AUC=a,exp57_mean_SELECT_PR_AUC=b,difference=b-a))
    del ds
if summary:
    out=ROOT/'exp57_verified_summary.csv'
    temp=out.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temp.replace(out)
    print('Verified complete datasets:',len(summary),'of 6')
