"""Post-hoc disabled interpolation control. All labels and verdicts are audited offline."""
from pathlib import Path as P
import numpy as np,json,hashlib,statistics
def read(path):return json.loads(P(path).read_bytes())
d=read('delivery/noInterp.design.json')
assert read('delivery/noInterp.done.json')['received']==38
def samples(r):
    with np.load('snapshots/'+r['id']+'.npz',allow_pickle=False) as z:
        a,b=z['x'],z['door']
        assert hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()==r['trace_sha']
    k=r['off_tick'];x=b[k:k+46,3]
    assert len(x)==46
    return float(abs(np.diff(x)).sum())
cases=[]
for block in range(8):
    for c in read('delivery/mix%02d.plan.json'%block)['jobs']:
        if c['group']!='mix4':continue
        tag=f"mix4-{c['task']}-{c['env']['slot']}-both-{c['profile']}-p6"
        a=read('receipts/'+tag+'.json')
        copied=tag in d['reuse']
        if copied:
            assert a['substep']['n']==0;b=a
        else:
            b=read('receipts/'+tag.replace('mix4','noInterp')+'.json')
            assert b['case']==dict(c,group='noInterp',interpolate=False)and b['id']in d['fresh']
            assert a['prefix']==b['prefix'] and a['initial']==b['initial']
        cases.append(dict(slot=a['env'],profile=a['profile'],reuse=copied,
           success=[r['pass_strict']and not r['off_fingers']for r in [b,a]],
           reason=[r['failure']for r in [b,a]],total_variation=[samples(b),samples(a)]if a['profile']=='reverse'else None))
assert len(cases)==64
print(json.dumps(dict(n=64,reused=sum(v['reuse']for v in cases),strict=[sum(v['success'][k]for v in cases)for k in [0,1]],
      changed=[v for v in cases if len(set(v['success']))>1],tv=[statistics.median(v['total_variation'][j]for v in cases if v['total_variation'])for j in (0,1)],rows=cases),indent=1,allow_nan=False))
