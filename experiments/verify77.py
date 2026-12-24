"""Verify per-seed coverage and means using only Python and the archived result tables."""
import csv,math,statistics
from pathlib import Path
from verify_exp57_summary import main,read,ROOT
main()
audit=read(ROOT/'exp57_completed_summary.csv')
assert {r['dataset'] for r in audit}=={'ai4i','scania','fd001','fd002','fd003','fd004'}
total=sum(int(r['seeds']) for r in audit)
assert total==25
for exp in range(58,62):
    for ds in (['ai4i','fd003','fd004'] if exp<60 else ['ai4i']):
        prefix=f'exp{exp}_{ds}'
        start=0 if exp==58 else exp*100
        n=10 if ds=='ai4i' else 3
        means=read(ROOT/(prefix+'_means.csv'))
        methods={m['method'] for m in means}
        assert len(means)==len(methods)==(6 if exp==61 else 5)
        rows=[]
        for s in range(start,start+n):
            t=read(ROOT/f'{prefix}_seed{s}.csv')
            assert len(t)==len(methods) and {r['method'] for r in t}==methods
            assert all(int(r['seed'])==s and r.get('data',ds)==ds for r in t)
            rows.extend(t)
        for m in means:
            for key in m.keys()-{'method'}:
                assert math.isclose(float(m[key]),statistics.mean(float(r[key]) for r in rows if r['method']==m['method']),abs_tol=1e-10,rel_tol=0)
        total+=n
        print(prefix,n,'runs checked')
assert total==77
print('77 runs. All archived means checked. Bootstrap intervals require prediction files.')
