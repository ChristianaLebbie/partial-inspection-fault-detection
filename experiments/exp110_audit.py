"""Check local FD001 mirrors against previously evaluated records."""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
rows = []
for split in ('train','test','RUL'):
    name = split+'_FD001.txt'
    ref = np.loadtxt(root/'data'/('cmapss' if split=='train' else 'exp64_external')/name)
    def check(source, candidate):
        np.testing.assert_array_equal(ref, candidate)
        rows.append(dict(source=source,split=split,rows=len(ref),identical=True))
    check('local_mirror', np.loadtxt(root.parent/'nasa87'/name))
    if split=='train':
        check('external_folder',np.loadtxt(root/'data/exp64_external'/name))
    for i,path in enumerate(sorted((root.parent/'DataSets').glob('CMAPSSData*.zip'))):
        with zipfile.ZipFile(path) as z, z.open(name) as f:
            check(f'archive_{i+1}',np.loadtxt(f))
assert len(rows)>=10
print(pd.DataFrame(rows))
pd.DataFrame(rows).to_csv(root/'results/exp110_audit.csv',index=False)
