"""Arithmetic and rejection tests on invented counts, never research results."""
import csv,tempfile
from pathlib import Path
from study import arms,schedules,header,load,analyze,K,ratio
rows=[]
for site in ['A','B']:
    for m in range(12):
        for s in schedules:
            for j,a in enumerate(arms):
                rows.append([site,site+str(m),s,a,1000,10,10,0,3,1,6,0,m%3,4+(m+j)%2,1,0,1200+j*50+m,0])
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder)/'test.csv'
    def write(data):
        with p.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(data)
    write(rows)
    d=load(p)
    result=analyze(d,'score')
    assert len(result)==len(analyze(d,'plan'))==K==76
    assert abs(result[0][5]-(5.5*1000/1205.5-5.5*1000/1255.5))<1e-10
    assert abs(result[18][5]-.6)<1e-10
    assert result[2][-1]=='INCONCLUSIVE'
    for broken in [rows[:-1],rows+[rows[0]],[rows[0][:-1]+[1]]+rows[1:]]:
        write(broken)
        try:load(p)
        except ValueError:continue
        raise AssertionError('Expected input rejection')
print('Synthetic tests passed for 76 contrasts, cost and alarm arithmetic, zero variance, missing arms, duplicates and lost alarms.')
