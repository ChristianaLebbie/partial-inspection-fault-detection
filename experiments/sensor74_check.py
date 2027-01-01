"""Independent enumeration of affordable false-call subsets from the saved trace."""
import csv
from itertools import combinations
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'results'
with (root/'sensor74_trace.csv').open() as f:
    rows=list(csv.DictReader(f))
bad=[a for a in rows if a['first']=='False']
good=[a for a in rows if a['first']=='True']
assert len(bad)==27 and len(good)==25
fields='pair T24 P24 opposite combined'.split()
required=[sum(1<<i for i,b in enumerate(bad) if all(float(b[k])>=float(g[k]) for k in fields)) for g in good]
forced=[b for i,b in enumerate(bad) if any(m&(1<<i) for m in required)]
eligible=[m for m in required if m.bit_count()<=7]
usable=[1<<i for i in range(27) if any(m&(1<<i) for m in eligible)]
best=max(sum((m&~sum(s))==0 for m in eligible) for s in combinations(usable,min(7,len(usable))))
assert (len(forced),sum(b['unit']=='74' for b in forced),best)==(23,15,17)
print('Verified 23 forced alarms, 15 on 74, ceiling 17. Forced flights on 74:',
      [b['cycle'] for b in forced if b['unit']=='74'])
