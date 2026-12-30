"""Inspection-level cost of suppression and rescue, by companion coverage."""
from exp139 import np,pd,r,files,sys
lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
blocks=[]
for group,path in enumerate(sys.argv[1:]):
    for f in files(path):
        seed,target=f.stem.split('_')
        x=np.load(f)
        old=x[:,4]>0
        consider=(x[:,6]>lim.loc[int(seed),target])&(x[:,3]>0)
        for j,name in [(5,'exclude'),(11,'replace')]:
            m=consider&(old!=(x[:,j]>0))
            z=x[m]
            blocks.append(pd.DataFrame(dict(replay=group,action=name,engine=z[:,0].astype(int),
                recent=np.where(z[:,7]==13,'all','partial'),gap=np.where(z[:,8]<=3,'short',np.where(np.isnan(z[:,8]),'first','long')),
                direction=np.where(z[:,4]>0,'withdraw','add'),correct=(z[:,j]>0)==(z[:,2]>0))))
d=pd.concat(blocks)
res=[]
for keys,v in d.groupby(['action','direction','recent','gap']):
    q=v.groupby('replay').correct.mean()
    res.append([*keys,len(v),v.engine.nunique(),v.correct.sum(),len(v)-v.correct.sum(),v.correct.mean(),q.min(),q.max()])
t=pd.DataFrame(res,columns='action change companion_coverage gap n engines corrections harms fraction min_replay max_replay'.split())
print(t.round(3).to_string(index=False))
t.to_csv(r/'exp141_disagreements.csv',index=False)
w=np.random.default_rng(141).multinomial(218,np.ones(218)/218,10000)
summary=[]
for name,v in d.groupby('action'):
    diff=[]
    rates=[]
    for change in ['add','withdraw']:
        q=v[v.direction==change].groupby('engine').correct.agg(['sum','size']).reindex(range(200001,200219),fill_value=0)
        assert q['size'].sum()==(v.direction==change).sum()
        rates.append(q['sum'].sum()/q['size'].sum())
        diff.append((w@q['sum'].values)/(w@q['size'].values))
    summary.append([name,*rates,rates[0]-rates[1],*np.percentile(diff[0]-diff[1],[2.5,97.5])])
a=pd.DataFrame(summary,columns='action add_fraction withdrawal_fraction difference lower upper'.split())
print(a)
a.to_csv(r/'exp141_direction.csv',index=False)
