"""Run the feature function alone on synthetic visits, without loading vehicle data."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
source=Path(__file__).with_name('exp80.py')
node=next(x for x in ast.parse(source.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='design')
cols=pd.Index(['1_0','2_0','2_1','3_0'])
groups=[['1_0'],['2_0','2_1'],['3_0']]
GROUP_OF={'A':['1'],'B':['2'],'C':['3']}
static=np.eye(2)
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'))
u=np.repeat([0,1],12)
t=np.tile(np.arange(12,dtype=float),2)
a=np.tile([0,1,2],8)
x=pd.DataFrame(np.arange(96).reshape(24,4).astype(float),columns=cols)
z=design(x,u,t,a)
m=np.array([cols.isin(g) for g in groups])[a]
np.testing.assert_equal(z,design(x.where(m,-9999.),u,t,a))
changed=x.copy()
changed.iloc[:12]=-1234
np.testing.assert_equal(z[12:],design(changed,u,t,a)[12:])
np.testing.assert_equal(z[:18],design(x.iloc[:18],u[:18],t[:18],a[:18]))
# Group A's last pair at time four was measured at times zero and three.
offset=2+len(cols)+3+3*3+2*len(cols)
assert z[4,offset]==4 and np.isnan(z[12,offset])
print('Masked values, prior vehicles and future visits excluded. Last-pair rate verified.')
