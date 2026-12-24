"""Post-hoc count of alarms gained/lost relative to stacking on the same examples."""
import numpy as np
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
rows=[]
for s in range(6000,6010):
    stem=f'exp60_ai4i_seed{s}'
    with np.load(root/'predictions'/(stem+'.npz')) as z:
        names=z['methods'].tolist()
        idx=names.index('constrained')
        old=z['alarm'][:,names.index('stack')]
        new=z['alarm'][:,idx]
        for group,mask in [('hidden',z['hidden']),('visible',z['visible']),('normal',z['y']==0)]:
            gain=int((mask&new&~old).sum())
            loss=int((mask&~new&old).sum())
            rows.append(dict(seed=s,group=group,records=int(mask.sum()),added=gain,removed=loss,net=gain-loss))
with (root/'exp60_tradeoff.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for key in ('hidden','visible','normal'):
    part=[r for r in rows if r['group']==key]
    print(key,{k:sum(r[k] for r in part) for k in ('records','added','removed','net')},'positive net',sum(r['net']>0 for r in part))
