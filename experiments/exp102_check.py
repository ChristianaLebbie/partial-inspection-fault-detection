"""Check group masking, rolling windows, gate expiry and reported contrasts."""
from exp102 import np,pd,stable,watch,inputs,masked,r,load_cmapss

ds=load_cmapss('FD002')
raw=np.loadtxt(r.parent/'data/cmapss/train_FD002.txt',max_rows=30)
g=np.resize(list(ds.groups),30)
obs=masked(raw,g,ds)
for i,group in enumerate(g):
    assert set(obs.iloc[i].dropna().index)==set(ds.groups[group]).intersection(stable+watch)
frame=pd.DataFrame(np.zeros((30,7)),columns=stable+watch)
frame.loc[1,'m7']=5
frame.loc[14,'m12']=5
frame.loc[15,'m2']=9
mu=pd.DataFrame(np.zeros((1,7)),columns=frame.columns)
u=np.repeat([0,1],15)
x,flag=inputs(frame,np.zeros(30,int),u,mu,mu+1)
assert np.flatnonzero(flag).tolist()==list(range(1,13))+[14]
for i in range(30):
    for j,width in enumerate([6,12,24]):
        a=max(i-width+1,15*(i//15))
        np.testing.assert_allclose(x[i,j*5:j*5+5],frame[stable].iloc[a:i+1].mean())
for stem in ['exp102','exp102_switch']:
    d=pd.read_csv(r/f'{stem}_scores.csv').set_index('cohort')
    tests=pd.read_csv(r/f'{stem}_tests.csv')
    assert len(d)==5 and len(tests)==10 and not tests.duplicated(['cohort','control']).any()
    for z in tests.itertuples():
        row=d.loc[z.cohort]
        assert abs(z.delta-(row.full-row[z.control]))<1e-12 and z.lower<=z.upper
        if row.switched==0:
            assert row.full==(row.mix if stem=='exp102' else row.exp101)
print('Verified masking, reset, expiry, rolling statistics and 20 contrasts.')
