from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp143_audit.csv')
b=pd.read_csv(r/'exp142_rates.csv').query("method=='retain'").set_index(['replay','seed','dirty'])
assert len(a)==24 and not a.duplicated(['group','seed','dirty']).any()
for z in a.itertuples():
    ref=b.loc[z.group,z.seed,z.dirty]
    assert z.fp==ref.fp and z.n==ref.negatives and z.budget==z.n//100
    assert z.required==max(0,z.fp+z.added-z.budget)
    assert (z.oracle_safe<z.required)==(z.oracle_loss>0)
    assert z.cleared<=z.fold_safe or z.lost>0
    assert z.fold_safe>=z.oracle_safe and z.fold_loss<=z.oracle_loss
    assert (z.fold_safe<z.required)==(z.fold_loss>0)
    if z.cleared>=z.required: assert z.lost>=z.fold_loss
    assert np.isclose(z.rate,(z.fp+z.added-z.cleared)/z.n)
print('Verified 24 baseline counts, budgets, and rate identities.')

