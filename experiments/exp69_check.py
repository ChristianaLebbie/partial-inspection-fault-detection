"""Check public arithmetic without training data. Use Python without -O."""
from pathlib import Path
import csv,math,statistics
base=Path(__file__).resolve().parents[1]/'results'
def read(name):
    with (base/('exp69_'+name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def equal(a,b):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-9),(a,b)
raw,means,ledger,paired,ablation=map(read,['metrics','means','calibration','paired','ablation'])
assert list(map(len,[raw,means,ledger,paired,ablation]))==[128,64,332,42,58]
for r in ledger:
    n,cap,spent,q,used=[int(r[v]) for v in ['healthy','cap','spent','quota','used']]
    assert cap==8*n//1000 and q==cap-spent and 0<=used<=q
for r in ablation:
    assert float(r['pooled_cut'])>=float(r['residual_cut'])
for r in raw:
    assert int(r['lost_first'])==0
    equal(r['yield_per_1000'],1000*int(r['added_tp'])/int(r['readings']))
    equal(r['FA_per100'],100*int(r['false_alarms'])/(int(r['rows'])-int(r['positives'])))
    equal(r['recall'],(int(r['added_tp'])+int(r['first_tp']))/int(r['positives']))
    if r['visible']:assert float(r['visible'])>=float(r['initial_visible'])
def key(r):
    return r['domain'],r['schedule'],r['method']
lookup={key(r):r for r in means}
assert len(lookup)==64
for group,r in lookup.items():
    data=[row for row in raw if key(row)==group]
    assert len(data)==(5 if group[0]=='AI4I' else 1)
    for field in r:
        if field not in ('domain','schedule','method') and r[field]:
            equal(r[field],statistics.mean(float(row[field]) for row in data))
for r in paired:
    ds,s,m=r['domain'],r['schedule'],r['metric']
    def val(name,field):
        return float(lookup[ds,s,name][field])
    if m=='FA_per100':x=val('learned',m)
    elif m=='FA_reduction_vs_union':x=val('union','FA_per100')-val('learned','FA_per100')
    elif m=='hidden_gain_pp':x=100*(val('learned','hidden')-val('floor','hidden'))
    else:x=val('learned','yield_per_1000')-val(m.split('_vs_')[1],'yield_per_1000')
    equal(r['estimate'],x)
    lo,hi=float(r['lower']),float(r['upper'])
    assert lo<=float(r['estimate'])<=hi
    assert str(hi<=1 if m=='FA_per100' else lo>0)==r['passed']
print('Verified 128 result rows, 332 calibration budgets, 58 ablations and 42 decisions. Bootstrap endpoints require raw scores.')
