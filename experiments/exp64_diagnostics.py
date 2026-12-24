"""Post-hoc diagnostic only. No test threshold is used for decisions."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
base=Path(__file__).resolve().parents[1]/'results'
rows=[]
for s in ['random','rotating']:
    for seed in range(6400,6410):
        with np.load(base/'predictions'/f'exp64_{s}_{seed}.npz') as z:
            h,v,y,p,b,c,f=[z[k] for k in ('hidden','visible','y','scores','alarm','cuts','fold')]
        for m,flag in [('first_only',b[:,0]),('second_only_strict',p[:,4]>c[f,4]),('protected',b[:,4])]:
            rows.append([s,seed,m,flag[h].mean(),flag[v].mean(),100*flag[y==0].mean()])
ai=pd.DataFrame(rows,columns=['schedule','seed','rule','hidden','visible','FA_per100'])
ai.to_csv(base/'exp64_protection_check.csv',index=False)
print(ai.groupby(['schedule','rule']).mean().round(4))
rows=[]
for i in range(1,5):
    for s in ['random','rotating']:
        fd=f'FD00{i}'
        with np.load(base/'predictions'/f'exp64_{fd}_{s}.npz') as z:
            p,y,c=[z[k] for k in ('scores','y','normal')]
        for j,m in enumerate(['first','fixed','uniform','matched','adaptive']):
            score=p[:,j]
            # Stage scores, not a ranking for the combined alarm.
            old=score>np.quantile(c[:,j],.993,method='higher')
            rows.append([fd,s,m,average_precision_score(y,score),old[y==1].mean(),100*old[y==0].mean()])
df=pd.DataFrame(rows,columns=['domain','schedule','method','score_AP','single_stage_recall','single_stage_FA'])
df.to_csv(base/'exp64_engine_diagnostics.csv',index=False)
print(df.pivot(index=['domain','schedule'],columns='method',values='score_AP').round(4))
print(df[df.method=='adaptive'].round(4).to_string(index=False))
