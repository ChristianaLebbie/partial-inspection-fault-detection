"""Fetch a fixed sample of XJTU-SY vibration measurements. No remote code."""
from pathlib import Path
import requests, numpy as np, time, io
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
cache=root/'data'/'exp123'
repo='amrinderminhas/XJTU-SY-Bearing-Dataset'
revision='649a8e499a9b1dd763073d7316b4d71686fabc97'

def get(url):
    for n in range(5):
        try:
            res=requests.get(url,timeout=45)
            res.raise_for_status()
            return res.content
        except requests.RequestException:
            if n==4: raise
            time.sleep(2**n)

def fetch(job):
    group,b,j,path=job
    dest=cache/f'{group}_{b}_{j}.npy'
    if dest.exists(): return
    raw=get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}')
    v=np.loadtxt(io.BytesIO(raw),skiprows=1,delimiter=',')
    assert v.shape==(32768,2) and np.isfinite(v).all()
    np.save(dest,v)

if __name__=='__main__':
    import json
    cache.mkdir(parents=True,exist_ok=True)
    files=json.loads(get(f'https://huggingface.co/api/datasets/{repo}/revision/{revision}'))['siblings']
    jobs=[]
    for g in (1,2,3):
        for b in range(1,6):
            paths=[v['rfilename'] for v in files if f'/Bearing{g}_{b}/' in v['rfilename'] and v['rfilename'].endswith('.csv')]
            paths.sort(key=lambda k:int(Path(k).stem))
            assert len(paths)>=25 and [int(Path(p).stem) for p in paths]==list(range(1,len(paths)+1))
            for j,index in enumerate(np.linspace(0,len(paths)-1,25).round().astype(int)):
                jobs.append((g,b,j,paths[index]))
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(fetch,jobs),1):
            if i%25==0: print(i,flush=True)
