"""CARE transfer. Local raw files and per-event features stay private."""
import sys,zipfile,tempfile,shutil
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
cache=root/'results/predictions'
seeds=range(122000,122003)

def features(z):
    # Current magnitude and causal summaries, missing visits contribute zero.
    x=np.nan_to_num(np.abs(z),nan=0.).clip(0,12)
    f=pd.DataFrame(dict(peak=x.max(1),mean=x.mean(1)))
    return pd.concat([f]+[f.rolling(k,min_periods=1).mean() for k in (12,72)],axis=1).to_numpy()

def process(b,farm):
    prefix='Wind Farm '+farm+'/'
    info=pd.read_csv(b.open(prefix+'event_info.csv'),sep=';').set_index('event_id')
    for event,row in info.iterrows():
        out=cache/f'exp122_{farm}_{event}.npz'
        if out.exists():
            continue
        path=prefix+f'datasets/{event}.csv'
        cols=pd.read_csv(b.open(path),sep=';',nrows=0).columns
        sensors=[k for k in cols if k.startswith('sensor_') and k.endswith('_avg')]
        assert len(sensors)>=14
        keys=[sensors[j] for j in np.linspace(0,len(sensors)-1,14,dtype=int)]
        df=pd.read_csv(b.open(path),sep=';',usecols=keys+['id','asset_id','train_test']).sort_values('id')
        assert df.asset_id.nunique()==1 and df.id.is_unique
        train=df.train_test.eq('train')
        test=df.train_test.eq('prediction')
        assert test.any() and train.any() and df.id[train].max()<df.id[test].min()
        x=df[keys].astype(float)
        scale=x[train].std().replace(0,np.nan)
        z=((x-x[train].mean())/scale).to_numpy()
        assert row.event_label in ('normal','anomaly')
        outputs={}
        for seed in seeds:
            rng=np.random.default_rng([seed,int(event),ord(farm)])
            order=rng.random(z.shape).argsort(axis=1)
            obs=np.where(order<7,z,np.nan)
            flag=pd.Series((obs[:,:2]>4).any(1)).rolling(12,min_periods=1).max().astype(bool).to_numpy()
            outputs[str(seed)]=np.column_stack([features(obs),features(obs[:,2:]),flag])[test]
        np.savez_compressed(out,asset=int(df.asset_id.iloc[0]),label=int(row.event_label=='anomaly'),**outputs)
        print(farm,event,len(outputs[str(seed)]),flush=True)
    assert len(list(cache.glob(f'exp122_{farm}_*.npz')))==len(info)

if __name__=='__main__':
    cache.mkdir(exist_ok=True,parents=True)
    path=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'external_data/care/CARE_To_Compare.zip'
    with zipfile.ZipFile(path) as z:
        for farm in 'ABC':
            with tempfile.TemporaryFile(dir=cache) as tmp:
                with z.open('Wind Farm '+farm+'.zip') as src:
                    shutil.copyfileobj(src,tmp,1024*1024)
                with zipfile.ZipFile(tmp) as b:
                    process(b,farm)
