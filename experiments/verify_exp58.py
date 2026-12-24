"""Check the AI4I summary using only archived per-seed tables and Python."""
import csv, math, statistics
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'results'
def read(tag):
    with (base/f'exp58_ai4i_{tag}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
methods=['current','all_history','gated_history','stack_all','stack_gated']
rows=[]
for seed in range(10):
    data=read(f'seed{seed}')
    assert [r['method'] for r in data]==methods
    assert all(r['data']=='ai4i' and int(r['seed'])==seed for r in data)
    rows.append(data)
means=read('means')
assert [r['method'] for r in means]==methods
for j,r in enumerate(means):
    for key in ['PR_AUC','recall','FA_per100','hidden','visible']:
        values=[float(t[j][key]) for t in rows]
        assert all(0<=x<=(100 if key=='FA_per100' else 1) for x in values)
        assert abs(statistics.mean(values)-float(r[key]))<1e-10
pair,=read('paired')
assert pair['dataset']=='ai4i' and int(pair['seeds'])==10
for field,key in [('PR_AUC','delta'),('hidden','hidden'),('visible','visible')]:
    differences=[float(t[4][field])-float(t[3][field]) for t in rows]
    assert abs(statistics.mean(differences)-float(pair[key]))<1e-10
    print(field,statistics.mean(differences),sum(x>0 for x in differences),'positive differences out of 10')
print('Verified means and paired differences. Bootstrap intervals require regenerated predictions.')
