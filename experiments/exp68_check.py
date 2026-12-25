"""Verify published aggregate tables without raw inputs. Run without -O."""
import csv,statistics,math
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'results'
def load(name):
    with (base/f'exp68_{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def same(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=0),(x,y)
def check(source,bounds,secondary):
    data=load(source)
    expected={}
    assert len(data)==(54 if secondary else 82)
    for ds in ['AI4I','FD001','FD002','FD003','FD004']:
        for s in ['random','rotating']:
            rows=[r for r in data if r['domain']==ds and r['schedule']==s]
            for r in rows:
                same(r['yield_per_1000'],1000*float(r['added_tp' if secondary else 'net_tp'])/float(r['readings']))
                if secondary:assert int(r['lost_first'])==0
            def mean(m,key):
                a=[float(r[key]) for r in rows if r['method']==m]
                assert len(a)==(5 if ds=='AI4I' else 1)
                return statistics.mean(a)
            for m in ['learned','prior']:
                expected[ds,s,'yield_vs_'+m]=mean('persistent','yield_per_1000')-mean(m,'yield_per_1000')
            expected[ds,s,'FA_per100']=mean('persistent','FA_per100')
            if ds=='AI4I' and not secondary:
                expected[ds,s,'hidden_vs_learned']=100*(mean('persistent','hidden')-mean('learned','hidden'))
                with (base/'exp67_means.csv').open(encoding='utf-8-sig') as f:
                    ref=next(r for r in csv.DictReader(f) if r['schedule']==s and r['method']=='first')
                expected[ds,s,'visible_vs_first']=100*(mean('persistent','visible')-float(ref['visible']))
    for r in load(bounds):
        m=r['metric']
        same(r['estimate'],expected.pop((r['domain'],r['schedule'],m)))
        lo,hi=float(r['lower']),float(r['upper'])
        assert lo<=float(r['estimate'])<=hi
        assert str(hi<=1 if m=='FA_per100' else lo>0 if m.startswith('yield') else lo>=-1)==r['passed']
    assert not expected
check('metrics','paired',False)
check('supplement','supplement_bounds',True)
raw=load('ims')
summary=load('ims_summary')
assert len(raw)==1800 and len(summary)==90
for row in summary:
    subset=[r for r in raw if all(row[c]==r[c] for c in ['run','schedule','last_percent','method'])]
    assert len(subset)==20 and len({r['seed'] for r in subset})==20
    for c in ['visits','eligible','hits','trigger','switched']:
        same(row[c],sum(int(r[c]) for r in subset))
    same(row['rate'],int(row['hits'])/int(row['eligible']))
    same(row['yield_per_1000'],1000*int(row['hits'])/int(row['visits']))
print('Checked 34 primary and 30 supplementary estimates and decisions plus 90 bearing summaries. Intervals require predictions.')
