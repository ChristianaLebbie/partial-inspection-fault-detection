"""152: choose regime-specific evidence using development schedules only."""
from exp151 import load,calibrate,measure,keys,fields,r,Path,sys,pd,np

def main(folder):
    old=pd.read_csv(r/'exp150_fleets.csv').query("method=='frozen'").set_index(keys).sort_index()
    ref=pd.read_csv(r/'exp151_fleets.csv')
    v=load(folder)
    cols=['first_lost','lost']
    def dev(t):
        return t[t.j<10].groupby('panel')[cols].sum()
    prior=dev(ref[ref.method=='blend_8'])
    tables=[]
    logs=[]
    decisions={}
    rankings=[]
    for w in [0,.125,.25,.375,.5,.625,.75,1]:
        score=(1-w)*v.pool+w*v.source
        sm=(1-w)*v.past+w*(2*v.recent-v.past)
        for trend in [-.25,0,.25,.5]:
            name=f'w{w}_trend{trend}'
            v['metric']=score+trend*(score-sm)
            limits=calibrate(v,old,'metric',10)
            ok=v.metric>=np.where(v.stable,limits[1],limits[0])
            t=measure(v,old,ok,name)
            assert t[t.j<10].passed.all()
            tables.append(t)
            logs.append([name,w,trend,*limits])
            decisions[name]=ok
            for stable,panels in [(True,[1,3]),(False,[2,4])]:
                ratio=dev(t).loc[panels]/prior.loc[panels]
                rankings.append([stable,name,ratio.to_numpy().max(),ratio.to_numpy().mean()])
    rank=pd.DataFrame(rankings,columns=['stable','method','worst_ratio','average_ratio'])
    def pick(g):
        return g.sort_values(['worst_ratio','average_ratio','method']).iloc[0].method
    stable=pick(rank[rank.stable])
    variable=pick(rank[~rank.stable])
    rank['chosen']=rank.method==np.where(rank.stable,stable,variable)
    rank.to_csv(r/'exp152_selection.csv',index=False)
    print('selected',stable,variable)
    def combine(a,b,name):
        t=measure(v,old,np.where(v.stable,decisions[a],decisions[b]),name)
        assert t[t.j<10].passed.all()
        return t
    tables.append(combine(stable,variable,'balanced'))
    # Fixed-switch comparator based on the 151 sensitivity analysis.
    tables.append(combine('w0.5_trend0','w0_trend0.5','simple_route'))
    a=pd.concat(tables,ignore_index=True)
    control=a[a.method=='w0.5_trend0'].set_index(keys).sort_index()
    assert np.array_equal(control[fields],ref[ref.method=='blend_10'].set_index(keys).sort_index()[fields])
    pd.DataFrame(logs,columns=['method','source_weight','trend','variable_cut','stable_cut']).to_csv(r/'exp152_cuts.csv',index=False)
    a.to_csv(r/'exp152_fleets.csv',index=False)
    for name,t in a.groupby('method'):
        if name in ['balanced','simple_route','w0.5_trend0',stable,variable]:
            print(name,t.passed.sum(),t.near_rate.max(),t[cols+['fp']].sum().tolist())
            print(t.groupby(['panel',t.j<10])[cols].sum().T.to_string())
if __name__=='__main__':
    main(Path(sys.argv[1]))

