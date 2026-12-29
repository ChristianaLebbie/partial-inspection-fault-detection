import zipfile,pandas as pd,struct,io
class Slice:
    def __init__(self,z,key):
        info=z.getinfo(key)
        assert info.compress_type==0
        self.f=z.fp
        self.f.seek(info.header_offset+26)
        self.base=info.header_offset+30+sum(struct.unpack('<HH',self.f.read(4)))
        self.size=info.file_size
        self.seek(0)
    def seek(self,n,whence=0):
        off=[0,self.tell(),self.size][whence]+n
        if off<0: raise OSError
        self.f.seek(self.base+off)
        return off
    def tell(self):return self.f.tell()-self.base
    def read(self,n=-1):
        left=max(0,self.size-self.tell())
        return self.f.read(left if n<0 else min(n,left))
    def seekable(self):return True

from exp122_prepare import root,cache,seeds,np
from pathlib import Path

def prepare(path):
    with zipfile.ZipFile(path) as z:
        for farm in 'BC':
            b=zipfile.ZipFile(Slice(z,'Wind Farm '+farm+'.zip'))
            prefix='Wind Farm '+farm+'/'
            info=pd.read_csv(b.open(prefix+'event_info.csv'),sep=';')
            for event in info.event_id:
                dst=cache/f'exp129_{farm}_{event}.npz'
                if dst.exists():continue
                key=prefix+f'datasets/{event}.csv'
                cols=pd.read_csv(b.open(key),sep=';',nrows=0).columns
                sensors=[k for k in cols if k.startswith('sensor_') and k.endswith('_avg')]
                keys=[sensors[j] for j in np.linspace(0,len(sensors)-1,14,dtype=int)]
                df=pd.read_csv(b.open(key),sep=';',usecols=keys+['id','asset_id','train_test']).sort_values('id')
                test=df.train_test.eq('prediction').to_numpy()
                if not test.any():test=(df.train_test!='train').to_numpy()
                assert df.asset_id.nunique()==1 and df.id.is_unique
                missing=df[keys].isna().to_numpy()
                out={}
                for seed in seeds:
                    ask=np.random.default_rng([seed,int(event),ord(farm)]).random(missing.shape).argsort(axis=1)<7
                    lost=(ask[:,:2]&missing[:,:2]).any(1)&(ask&~missing).any(1)
                    flag=pd.Series(lost).rolling(12,min_periods=1).max().to_numpy(bool)
                    out[str(seed)]=np.stack([lost[test],flag[test]],1)
                np.savez_compressed(dst,asset=int(df.asset_id.iloc[0]),**out)
                print(farm,event,flush=True)

if __name__=='__main__':
    prepare(root.parent/'external_data/care/CARE_To_Compare.zip')
