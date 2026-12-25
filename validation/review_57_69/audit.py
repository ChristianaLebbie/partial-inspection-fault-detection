"""Rebuild the evidence checks from public CSVs. Run with Python 3.10+."""
import csv,statistics as st,math,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parents[1]/'results'
sources={}
def load(n):
    path=base/('exp'+n+'.csv')
    sources[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,fields,rows):
    with (here/name).open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(fields.split())
        out.writerows(rows)
def match(t,**args):
    return [r for r in t if all(r[k]==v for k,v in args.items())]
def check(v,w):
    assert math.isclose(float(v),float(w),rel_tol=0,abs_tol=1e-9),(v,w)
r=load('57_consistency')
assert len(r)==24 and sum(float(x['delta'])<0 for x in match(r,baseline='STACK_CHS'))==4
assert len(load('57_verified_summary'))==6
for e in (58,59):
    for ds in ('ai4i','fd003','fd004'):
        x,=load(f'{e}_{ds}_paired')
        assert float(x['lower'])<=0<=float(x['upper'])
for e in [60,61]:
    assert float(match(load(f'{e}_ai4i_paired'),metric='hidden_minus_stack')[0]['upper'])<0
counts=[]
for e in range(62,70):
    data=load(f'{e}_paired')
    yes=0
    for row in data:
        m=row['metric']
        lo,hi=float(row['lower']),float(row['upper'])
        assert lo<=float(row['estimate'])<=hi
        if m=='FA_per100': ok=hi<=1
        elif m.startswith('visible_vs_') or (e in [67,68] and m=='hidden_vs_learned'):ok=lo>=-1
        else:ok=lo>0
        if 'passed' in row:assert str(ok)==row['passed'],(e,row)
        yes+=ok
    counts.append([e,yes,len(data),f'exp{e}_paired.csv'])
for file in ['64_external_bounds','65_regime_bounds','68_supplement_bounds']:
    data=load(file)
    yes=0
    for row in data:
        ok=float(row['upper'])<=1 if row['metric']=='FA_per100' else float(row['lower'])>0
        assert str(ok)==row.get('passed',row.get('pass'))
        yes+=ok
    counts.append([file,yes,len(data),f'exp{file}.csv'])
save('bounds.csv','study criteria_met criteria_evaluated source',counts)
for file in ['63_secondary','64_secondary','65_sensor','66_temporal','66_ims_summary','67_ims_summary','68_ims_summary','68_supplement','69_ablation','69_metrics']:
    load(file)
# Compare only the common binary arms under the original split thresholds.
rows=[]
summary=[]
for e in [66,67,69]:
    for s in ['random','rotating']:
        for seed in range(e*100,e*100+5):
            t=load(str(e)+('_base' if e==69 else '')+f'_{s}_{seed}')
            r={x['method']:x for x in t}
            assert len(t)==len(r) and all(int(x['seed'])==seed and x['schedule']==s for x in t)
            for m in ['adaptive' if e==66 else 'learned','log_gain','per_sensor','brier']:
                x=r[m]
                net=(float(x['recall'])-float(r['first']['recall']))*348
                cost=float(x['new_sensors'])*10000
                check(net,round(net));check(cost,round(cost))
                rows.append([e,s,seed,'learned' if m=='adaptive' else m,round(net),round(cost),1000*net/cost,float(x['hidden'])*100,float(x['visible'])*100,float(x['FA_per100'])])
        for m in ['log_gain','per_sensor','brier']:
            a=[r for r in rows if r[:2]==[e,s] and r[3]=='learned']
            b=[r for r in rows if r[:2]==[e,s] and r[3]==m]
            assert len(a)==len(b)==5
            diffs=[st.mean(x[j]-y[j] for x,y in zip(a,b)) for j in [6,7,8,9]]
            ratio=1-sum(x[5] for x in a)/sum(x[5] for x in b)
            summary.append([e,s,m,sum(x[6]>y[6] for x,y in zip(a,b)),*diffs,100*ratio])
save('common_runs.csv','study schedule seed method net_detections new_readings yield_per1000 hidden_pct visible_pct FA_per100',rows)
save('common_comparisons.csv','study schedule comparator yield_wins_of_5 yield_delta hidden_delta_pp visible_delta_pp FA_delta reading_reduction_pct',summary)
save('source_hashes.csv','source sha256',sorted(sources.items()))
print(counts)
for m in ['log_gain','per_sensor','brier']:
    t=[r for r in summary if r[2]==m]
    print(m,'seed wins',sum(x[3] for x in t),'cell wins',sum(x[4]>0 for x in t),'means',*[round(st.mean(x[j] for x in t),4) for j in range(4,9)],'hidden wins',sum(x[5]>0 for x in t))
print(len(sources),'sources')
