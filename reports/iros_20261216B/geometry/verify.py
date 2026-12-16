"""Local consistency checks for the compact evidence. No server, CUDA or simulation needed."""
from hashlib import sha256
from pathlib import Path as P
import json
import csv
import numpy as np
from selector import conflict, action_set

run=json.loads(P('run.json').read_bytes())
timing=json.loads(P('timing.json').read_bytes())
current=P('selector.py').read_bytes()
baseline=current.split(b'\n\ndef rot(')[0].replace(b',signed=solution[-1]',b'')
assert sha256(baseline).hexdigest()==run['files']['selector.py']
for name in ['selector.py','check.py','sweep.py','sources.csv']:
    expected={**run['files'],**timing['files']}[name]
    assert sha256(P(name).read_bytes()).hexdigest()==expected,name
sources=list(csv.DictReader(open('sources.csv')))
angles=list(csv.DictReader(open('angles.csv')))
cases=list(csv.DictReader(open('cases.csv')))
data=json.loads(P('summary.json').read_bytes())
assert len(sources)==672==len({r['id'] for r in sources})
assert len(angles)==89 and len(cases)==213
assert len(data)==6 and sum(row['13']['all']['n'] for k,row in data.items() if k.endswith('_1'))==run['poses']==7469
assert timing['calls']==2*run['poses']==14938
assert action_set(False)[0]==action_set(True)[0]==run['actions']
for k,row in data.items():
    a=[r for r in angles if r['panel']==k]
    assert sum(int(r['poses']) for r in a)==row['13']['all']['n']
    assert sum(int(r['best_above_025']) for r in a)==row['13']['all']['rates']['0.25']['all_unsafe']
    for n in ('13','11'):
        for sub in ('all','disjoint'):
            tab=row[n][sub]
            assert tab['methods']['refined']['best']==tab['n']
for r in cases:
    assert float(r[r['rank']])<=min(float(r[k]) for k in run['actions'])+1.e-8
for x in (-1.,-.997,0.,.8,1.):
    q=np.array([x,np.sqrt(1-x*x),0.])
    limit,cost=conflict([1.,0.,0.],q,1.75,5.)
    assert np.isclose(limit,5.*q[1])
    if abs(x)==1:assert cost==1.75
    if x==0:assert cost==0
print('Verified 672 source IDs, 7469 poses, 14938 numerical cross-checks, 89 bins, 213 case rows.')
