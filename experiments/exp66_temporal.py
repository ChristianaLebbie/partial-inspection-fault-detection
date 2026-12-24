"""Experiment 66 temporal temperature diagnostic."""
from pathlib import Path
import numpy as np
import pandas as pd
import zipfile
root=Path(__file__).resolve().parents[1]
base=root/'results'
archive=zipfile.ZipFile(root/'data'/'exp65'/'sensors.zip')
def read(key):
    t=pd.read_csv(archive.open('data_'+key+'.csv'),encoding='latin1')
    return t.filter(regex=r'^Temp_Inside_[012] ').to_numpy(float)
clean=read('standard')
assert clean.shape==(72500,3)
rng=np.random.default_rng(6507)
order=np.repeat([rng.permutation(3) for _ in range(1450)],50,axis=0)
cal=clean[36250:50750]
# Maximum healthy spread across any pair from calibration, rounded to instrument resolution.
limit=np.round(np.ptp(cal,axis=1),1).max()
primary=pd.read_csv(base/'exp65_sensor.csv')
rows=[]
for s in ['random','rotating']:
    for k in ['offset_2','drift_0_0025','noise_0dB']:
        with np.load(base/'predictions'/f'exp65_sensor_{s}_{k}.npz') as z:
            p,c,a,b,label=[z[j] for j in ['scores','cut','first','actions','label']]
        x=np.vstack([clean[50750:],read(k)[50750:]])
        idx=np.tile(order[50750:],(2,1))
        changed=x[:,2]!=np.tile(clean[50750:,2],2)
        assert np.array_equal(np.where(changed,idx.argmax(1),3),label)
        x=np.take_along_axis(x,idx,axis=1)
        h=changed&(label!=a)
        v=changed&(label==a)
        assert (a[:,None]!=b).all()
        old=p>c[:4]
        old[:,1:] |= p[:,0:1]>c[4]
        for j,m in enumerate(['first','fixed','uniform','adaptive']):
            q=primary.query('schedule==@s and defect==@k and method==@m').iloc[0]
            np.testing.assert_allclose([old[h,j].mean(),old[v,j].mean(),100*old[~changed,j].mean()],
                                       [q.hidden,q.visible,q.FA_per100],atol=1e-12,rtol=0)
            if j==0:continue
            r=np.arange(len(a))
            gap=np.round(np.abs(x[r,a]-x[r,b[:,j-1]]),1)
            trailing=pd.Series(gap).groupby(r//50).rolling(5,min_periods=1).max().to_numpy()
            assert np.all(trailing>=gap) and np.array_equal(trailing[::50],gap[::50])
            alarm=(trailing>limit)|(p[:,0]>c[4])
            rows.append([s,k,m,limit,alarm[h].mean(),alarm[v].mean(),100*alarm[~changed].mean()])
out=pd.DataFrame(rows,columns=['schedule','defect','method','limit_C','hidden','visible','FA_per100'])
print(out[out.method=='adaptive'].round(4))
out.to_csv(base/'exp66_temporal.csv',index=False)
