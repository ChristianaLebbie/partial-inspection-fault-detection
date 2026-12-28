"""Retrieve one complete trajectory per PRONOSTIA bearing."""
from exp123_fetch import get,root,np,ThreadPoolExecutor,io
import json
cache=root/'data/exp124'
repo='amrinderminhas/PRONOSTIA-Bearing-Dataset'
rev='ea369858b305d55452028ca8d8231dfc8c88c400'
def fetch(job):
    g,b,j,path=job
    dest=cache/f'{g}_{b}_{j}.npy'
    if dest.exists(): return
    data=get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}')
    x=np.loadtxt(io.BytesIO(data.replace(b";",b",")),delimiter=",",usecols=(4,5))
    assert x.shape==(2560,2) and np.isfinite(x).all()
    np.save(dest,x)
if __name__=='__main__':
    cache.mkdir(exist_ok=True,parents=True)
    files=[v['rfilename'] for v in json.loads(get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}'))['siblings']]
    jobs=[]
    for g,num in enumerate([7,7,3],1):
        for b in range(1,num+1):
            split='TRAINING_SET' if b<=2 else 'VALIDATION_SET'
            key=f'/Bearing{g}_{b}/acc_'
            p=sorted(s for s in files if key in s and split in s and s.endswith('.csv'))
            short=sum(key in s and 'TEST_SET' in s and s.endswith('.csv') for s in files)
            print(g,b,len(p),short,flush=True)
            assert len(p)>max(24,short)
            for j,i in enumerate(np.linspace(0,len(p)-1,25).round().astype(int)):
                jobs.append((g,b,j,p[i]))
    with ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(fetch,jobs),1):
            if i%25==0: print(i,flush=True)
