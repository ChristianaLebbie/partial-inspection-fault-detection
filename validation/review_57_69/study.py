"""Planning and scoring for a proposed external study. Aggregated machine rows only."""
import csv,math,sys
from statistics import NormalDist,mean,stdev
from pathlib import Path
from collections import defaultdict
arms=['candidate','log_gain','per_sensor','brier','coverage','prior','no_history']
schedules=['random','rotating']
counts='healthy hidden visible unknown first_fp first_h first_v first_u added_fp added_h added_v added_u readings lost_first'.split()
header=['site','machine','schedule','method']+counts
K=2*len(schedules)*(3*(len(arms)-1)+1)
z=NormalDist().inv_cdf(1-.05/K)
power_z=NormalDist().inv_cdf(1-.10/K)
def require(ok,msg):
    if not ok:raise ValueError(msg)
def load(path):
    data=defaultdict(dict)
    owner={}
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames==header,'Use machine_template.csv header')
        for r in reader:
            site,m,s,a=[r[x].strip() for x in header[:4]]
            require(site and m and a in arms and s in schedules,'Invalid identifiers')
            require(owner.setdefault(m,site)==site,'Machine shared across sites')
            group=data[site,s,m]
            require(a not in group,'Duplicate machine arm')
            v={k:int(r[k]) for k in counts}
            require(min(v.values())>=0 and v['lost_first']==0,'Negative count or first alert lost')
            for k,t in zip(['fp','h','v','u'],counts[:4]):
                require(v['first_'+k]+v['added_'+k]<=v[t],'Overlapping events or invalid total')
            eligible=sum(v[t] for t in counts[:4])-sum(v[t] for t in counts[4:8])
            require(eligible<=v['readings']<=3*eligible,'Sensor count outside 1-3 per first negative')
            if group:
                ref=next(iter(group.values()))
                require(all(v[t]==ref[t] for t in counts[:8]),'Unmatched initial counts')
            group[a]=v
    require(len(set(owner.values()))==2,'Exactly two independent site cohorts required')
    for m,site in owner.items():
        for s in schedules:
            require(set(data[site,s,m])==set(arms),'Missing arm or schedule')
        x,y=[data[site,s,m]['candidate'] for s in schedules]
        require(x['healthy']==y['healthy'] and sum(x[t] for t in counts[1:4])==sum(y[t] for t in counts[1:4]),'Unmatched schedule outcomes')
    return data
def ratio(items,keys,total,factor):
    num=[sum(r[k] for k in keys) for r in items]
    den=[r[total] for r in items]
    require(sum(den)>0,'No observations for '+total)
    value=sum(num)/sum(den)
    mean_den=mean(den)
    return factor*value,[factor*(x-value*y)/mean_den for x,y in zip(num,den)]
def analyze(data,mode):
    output=[]
    for site in sorted({k[0] for k in data}):
        for s in schedules:
            groups=[v for (a,b,m),v in data.items() if a==site and b==s]
            n=len(groups)
            require(n>=2,'Insufficient machines')
            vals={}
            for a in arms:
                r=[g[a] for g in groups]
                vals[a]=[ratio(r,['added_h','added_v','added_u'],'readings',1000),
                         ratio(r,['first_h','added_h'],'hidden',100),
                         ratio(r,['first_v','added_v'],'visible',100)]
            def emit(metric,arm,point,influence,margin,gap):
                sd=stdev(influence)
                lower=point-z*sd/math.sqrt(n)
                # Design alternative is supplied by the protocol, never the observed test effect.
                size=math.ceil(((z+power_z)*sd/gap)**2) if sd>0 else None
                if mode=='plan':
                    output.append([site,s,metric,arm,n,sd,gap,size or 'INCONCLUSIVE'])
                else:
                    result='INCONCLUSIVE' if sd==0 else ('PASS' if lower>margin else 'FAIL')
                    output.append([site,s,metric,arm,n,point,lower,margin,result])
            for arm in arms[1:]:
                for j,metric in enumerate(['yield_gain','hidden_pp','visible_pp']):
                    p,x=vals['candidate'][j]
                    q,y=vals[arm][j]
                    emit(metric,arm,p-q,[i-k for i,k in zip(x,y)],0 if j==0 else -1,.5 if j==0 else 1)
            p,x=ratio([g['candidate'] for g in groups],['first_fp','added_fp'],'healthy',100)
            emit('headroom_to_1_FA','absolute',1-p,[-i for i in x],0,.3)
    require(len(output)==K,'Missing contrast')
    return output
if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1] not in ('plan','score'):
        raise SystemExit('python study.py plan|score machine_counts.csv')
    mode=sys.argv[1]
    out=analyze(load(Path(sys.argv[2])),mode)
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['site','schedule','metric','comparator','machines']+(['pilot_sd','design_gap','n_per_site'] if mode=='plan' else ['estimate','lower','margin','result']))
    writer.writerows(out)
