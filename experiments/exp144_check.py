from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
s=pd.read_csv(r/'exp144_results.csv')
base=pd.read_csv(r/'exp143_audit.csv').set_index(['group','seed','dirty'])
c=pd.read_csv(r/'exp144_calibration.csv')
assert len(s)==120 and len(c)==10 and not s.duplicated(['group','seed','dirty','evidence','mode']).any()
for key,t in s.groupby(['group','seed','dirty']):
    assert len(t)==4
    for col in ['fp','n','recovered','added']:
        assert t[col].nunique()==1
        if key[0]!='fresh': assert t[col].iloc[0]==base.loc[key,col]
    assert (t.cleared<=t.fp).all() and (t.first_lost<=t.lost).all()
    assert (t.intact_lost<=t.lost).all()
    assert np.allclose(t.rate,(t.fp+t.added-t.cleared)/t.n)
    assert (t[t.evidence=='history'].extra_readings==0).all()
    assert t[t.evidence=='acquire'].extra_readings.nunique()==1
s['pass']=s.rate<=.01
s['net']=s.recovered+s.cleared-s.lost-s.added
for title,t in [('prior',s[s.group!='fresh']),('fresh',s[s.group=='fresh']),('all',s)]:
    print(title,t.groupby(['evidence','mode']).agg({'pass':'sum','rate':'max','lost':'sum','first_lost':'sum','first':'sum','recovered':'sum','added':'sum','cleared':'sum','net':'sum','extra_readings':'sum'}).to_string())
print('143:',(base.rate<=.01).sum(),base.lost.sum(),base.cleared.sum())
# Independently recompute first-alert and acquisition counts from ordered replay arrays.
import sys
assert len(sys.argv)==6
for label,folder in zip(['original','repeat','third','new','fresh'],sys.argv[1:]):
    d=s[(s.group==label)&(s.evidence=='acquire')&(s['mode']=='protect')]
    sources=sorted(Path(folder).glob('13100?_m*.npy'))
    assert len(sources)==6
    for row in d.itertuples():
        first=alarms=ng=fp=0
        for f in sources:
            if not f.name.startswith(str(row.seed)):continue
            x=np.load(f,mmap_mode='r')
            m=(x[:,3]>0)==row.dirty
            alarm=m&(x[:,4]>0)
            if not row.dirty:
                first+=np.unique(x[alarm&(x[:,2]>0),0]).size
            alarms+=alarm.sum()
            ng+=(m&(x[:,2]==0)).sum()
            fp+=(alarm&(x[:,2]==0)).sum()
        assert (row.n,row.fp,row.first,row.extra_readings)==(ng,fp,first,9*alarms)
print('Verified all baseline counts, first true warnings and acquisition volumes.')

