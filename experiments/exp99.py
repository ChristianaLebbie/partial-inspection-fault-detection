"""Screen candidate FD004 files. Numerical content, not file names, defines duplication."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
data=root/'data'
def split(x):
    assert x.shape[1]==26 and np.isfinite(x).all()
    a=x[np.lexsort((x[:,1],x[:,0]))].copy()
    a[a==0]=0
    for z in np.split(a,np.where(np.diff(a[:,0]))[0]+1):
        assert np.array_equal(z[:,1],np.arange(len(z))+1)
        yield int(z[0,0]),z[:,1:].tobytes(),z[:,5:]

def main():
    folder=data/'exp64_external'
    known={}
    sensors=set()
    rul=np.loadtxt(folder/'RUL_FD004.txt')
    for part in ['train','test']:
        x=np.loadtxt(folder/f'{part}_FD004.txt')
        if part=='train':
            np.testing.assert_array_equal(x,np.loadtxt(data/'cmapss/train_FD004.txt'))
        for i,key,v in split(x):
            assert key not in known
            known[key]=0 if part=='train' else rul[i-1]
            sensors.update(row.tobytes() for row in v)
    assert len(known)==497
    rows=[]
    def check(source,part,x,labels=None):
        count=duplicate=overlap=bad=0
        for i,key,v in split(x):
            count+=1
            overlap+=sum(row.tobytes() in sensors for row in v)
            if key in known:
                duplicate+=1
                bad+=int(known[key]!=(0 if part=='train' else labels[i-1]))
        rows.append(dict(source=source,split=part,engines=count,cycles=len(x),
                         exact_trajectories=duplicate,matching_sensor_rows=overlap,
                         conflicting_labels=bad,unmatched=count-duplicate))
    for part in ['train','test']:
        check('public_mirror',part,np.loadtxt(data/f'exp99_{part}.txt'),np.loadtxt(data/'exp99_rul.txt'))
        folder2=root.parent/'nasa87'
        if folder2.exists():
            check('local_copy',part,np.loadtxt(folder2/f'{part}_FD004.txt'),np.loadtxt(folder2/'RUL_FD004.txt'))
    archives=[root.parent/'DataSets'/name for name in ['CMAPSSData.zip','CMAPSSData (1).zip','pfi_experiments_code.zip']]
    archives.append(root.parent/'pfi_experiments_code.zip')
    for j,path in enumerate(archives):
        if not path.exists():
            continue
        with ZipFile(path) as z:
            files={Path(f).name:f for f in z.namelist()}
            for part in ['train','test']:
                filename=f'{part}_FD004.txt'
                if filename in files:
                    labels=np.loadtxt(z.open(files['RUL_FD004.txt'])) if part=='test' else None
                    check(f'archive_{j+1}',part,np.loadtxt(z.open(files[filename])),labels)
    d=pd.DataFrame(rows)
    print(d.to_string(index=False))
    d.to_csv(root/'results/exp99_screen.csv',index=False)

if __name__=='__main__':
    main()
