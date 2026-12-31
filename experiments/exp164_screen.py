"""Screen local raw engine histories irrespective of file names or engine numbering."""
from exp99 import split,root,data,ZipFile,np,pd
from hashlib import sha256
from pathlib import Path
def keys(x):
    return [sha256(k).digest() for _,k,_ in split(np.loadtxt(x))]
seen=set()
for k in range(1,5):
    for part in ['train','test']:
        seen.update(keys(data/'exp64_external'/f'{part}_FD00{k}.txt'))
assert len(seen)==1416
seen.update(keys(data/'exp96_mirror.txt'))
rows=[]
def check(src,f):
    v=keys(f)
    rows.append([src,len(v),sum(x in seen for x in v),len(set(v)-seen)])
for f in sorted((root.parent/'nasa87').glob('*_FD00?.txt')):
    if f.name.startswith(('test','train')): check('copy_'+f.name,f)
for i,f in enumerate([root.parent/'DataSets'/x for x in ['CMAPSSData.zip','CMAPSSData (1).zip','pfi_experiments_code.zip']]+[root.parent/'pfi_experiments_code.zip']):
    if not f.exists(): continue
    with ZipFile(f) as z:
        for member in z.namelist():
            name=Path(member).name
            if name.startswith(('test_FD00','train_FD00')) and name.endswith('.txt'):
                with z.open(member) as stream: check(f'archive{i}_'+name,stream)
df=pd.DataFrame(rows,columns=['source','records','known','unmatched'])
print(df.sum(numeric_only=True))
df.to_csv(root/'results/exp164_screen.csv',index=False)
