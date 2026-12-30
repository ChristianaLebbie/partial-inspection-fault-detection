"""Post hoc check of recent evidence, using no outcome inputs at inference."""
from exp151 import *
old=pd.read_csv(r/'exp150_fleets.csv').query("method=='frozen'").set_index(keys).sort_index()
v=load(Path(sys.argv[1]))
tables=[]
logs=[]
for source,past in [('pool','past'),('blend','recent')]:
    for weight in [-.5,.5,1.]:
        v['score']=v[source]+weight*(v[past]-v[source])
        for budget in [8,10]:
            method=f'{source}_{weight}_{budget}'
            limits=calibrate(v,old,'score',budget)
            t=measure(v,old,v.score>=np.where(v.stable,limits[1],limits[0]),method)
            assert t[t.j<10].passed.all()
            tables.append(t)
            logs.append([method,*limits])
            print(method,t.passed.sum(),t.first_lost.sum(),t.groupby('panel').first_lost.sum().tolist(),t.lost.sum(),t.fp.sum())
pd.concat(tables).to_csv(r/'exp151_history.csv',index=False)
pd.DataFrame(logs,columns=['method','variable_or_short','stable']).to_csv(r/'exp151_history_cuts.csv',index=False)
