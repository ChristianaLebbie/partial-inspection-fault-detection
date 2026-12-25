"""Portable checks for published tables. Needs no datasets or third-party packages."""
import csv
import math
import statistics
from pathlib import Path

base=Path(__file__).resolve().parents[1]/'results'
def read(name):
    with (base/('exp67_'+name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def same(a,b):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-9),(a,b)
def check_ims():
    raw=read('ims')
    summary=read('ims_summary')
    keys=['run','schedule','last_percent','method']
    def key(r):
        return tuple(r[x] for x in keys)
    assert len(raw)==1800 and len(set(map(key,summary)))==len(summary)==90
    for row in summary:
        sel=[r for r in raw if key(r)==key(row)]
        assert len(sel)==20 and {int(r['seed']) for r in sel}==set(range(6710,6730))
        for field in ['visits','eligible','hits','trigger','switched']:
            same(row[field],sum(int(r[field]) for r in sel))
        assert all(0<=int(r['hits'])<=int(r['eligible'])<=int(r['visits']) for r in sel)
        same(row['rate'],int(row['hits'])/int(row['eligible']))
        same(row['yield_per_1000'],1000*int(row['hits'])/int(row['visits']))
    print('Verified bearing summaries from 1,800 rows.')
def check_ai():
    raw=read('yields')
    summary=read('means')
    paired=read('paired')
    assert len(raw)==70 and len(summary)==14 and len(paired)==16
    for s in ['random','rotating']:
        values={r['method']:r for r in summary if r['schedule']==s}
        assert len(values)==7
        for seed in range(6700,6705):
            data=read(f'{s}_{seed}')
            assert len(data)==7 and set(values)=={r['method'] for r in data}
            initial=float(data[0]['recall'])
            for r in data:
                m=r['method']
                out,=[a for a in raw if a['schedule']==s and a['method']==m and int(a['seed'])==seed]
                for field in ['hidden','visible','FA_per100','recall','new_sensors','PR_AUC','reveal_rate']:
                    same(r[field],out[field])
                # AI4I-PMDI has 348 positives among 10,000 rows.
                same(out['net_tp'],348*(float(r['recall'])-initial))
                same(out['extra_readings'],10000*float(r['new_sensors']))
                if m!='first':
                    same(out['yield_per_1000'],1000*float(out['net_tp'])/float(out['extra_readings']))
        for m,row in values.items():
            sel=[r for r in raw if r['schedule']==s and r['method']==m]
            assert len(sel)==5
            for field in ['hidden','visible','FA_per100','new_sensors','net_tp','extra_readings','yield_per_1000']:
                if row[field]:same(row[field],statistics.mean(float(r[field]) for r in sel))
        def diff(field,ref):
            return float(values['hybrid'][field])-float(values[ref][field])
        expected={'yield_vs_'+m:diff('yield_per_1000',m) for m in values if m not in ['first','hybrid']}
        expected.update(hidden_vs_learned=100*diff('hidden','learned'),visible_vs_first=100*diff('visible','first'),FA_per100=float(values['hybrid']['FA_per100']))
        for row in paired:
            if row['schedule']!=s:continue
            m=row['metric']
            same(row['estimate'],expected.pop(m))
            lo,hi=float(row['lower']),float(row['upper'])
            assert lo<=float(row['estimate'])<=hi
            passed=hi<=1 if m=='FA_per100' else lo>0 if m.startswith('yield') else lo>=-1
            assert str(passed)==row['passed']
        assert not expected
    print('Verified AI4I net counts, yields, means and decision flags. Intervals require local predictions.')
if __name__=='__main__':
    check_ims()
    check_ai()
