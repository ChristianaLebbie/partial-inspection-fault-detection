"""Descriptive paired changes only. Repeated records across schedules."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp60_constrained import *
d=load_ai4i()
parts=[]
for s in range(6000,6010):
    sch=np.asarray(ai4i_realistic(d,s+100))
    x=apply_schedule(d.X,sch,d.groups)
    age=past_features(x,d.unit,d.order,stats=('last','stale'))[['stale_air','stale_proc','stale_wear']].where(x[['air','proc','wear']].isna().to_numpy()).min(axis=1)
    with np.load(root/f'results/predictions/exp60_ai4i_seed{s}.npz') as z:
        a=z['alarm']
        assert np.array_equal(d.y,z['y']) and np.array_equal(d.unit,z['unit'])
        kind=np.select([z['hidden'],z['visible'],d.y==0],['hidden','visible','normal'],'other')
        parts.append(pd.DataFrame(dict(group=sch,age=np.select([age==1,age>1],['recent','older'],'absent'),kind=kind,
            experts=np.array(['neither','history','current','both'])[2*a[:,0].astype(int)+a[:,1]],stack=a[:,2].astype(int),
            constrained=a[:,4].astype(int),free=a[:,3].astype(int),lost=a[:,2]&~a[:,4],added=~a[:,2]&a[:,4])))
df=pd.concat(parts)
out=[]
for field in ['group','age','experts']:
    g=df.groupby(['kind',field]).agg(n=('lost','size'),lost=('lost','sum'),added=('added','sum'),stack=('stack','sum'),constrained=('constrained','sum'),free=('free','sum'))
    print(g.loc[['hidden','visible','normal']].to_string())
    out.append(g.reset_index().rename(columns={field:'level'}).assign(feature=field))
pd.concat(out).to_csv(root/'results/exp60_diagnosis.csv',index=False)
