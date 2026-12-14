"""Closed-loop development cases. No selection on the later evaluation roots."""
from pool54 import job,runset,restrict,save,now,ROOT
from itertools import product

FILES=['src/'+s+'.py' for s in ('control','contact_ik','body','impedance','prediction','learning54')]
FILES+=['weights/plain-3.pt','weights/structured-3.pt']
def verify_pairs(rows):
    groups={}
    for r in rows:
        if r['profile'] not in ('sustain','release','reverse','resist','constant'):continue
        groups.setdefault((r['env'],r['law'],r['domain'],r['task']),[]).append(r)
    checks=[]
    for key,group in groups.items():
        if len(group)<2:continue
        full=all(r['branch'] is not None for r in group)
        if full:
            assert all(r['branch']==group[0]['branch'] for r in group),key
        else:
            assert all(r['branch'] is None and r['digest']==group[0]['digest'] for r in group),key
        checks.append(dict(key=key,matched=full,early=not full,complete=full and all(r['pass_strict'] for r in group)))
    return checks

if __name__=='__main__':
    with restrict():
        cases=[(4,'quiet','A'),(4,'quiet','D'),(4,'quiet','E'),(0,'assist','E'),
               (6,'sustain','E'),(6,'release','E')]
        more=[(4,'quiet','structured'),(4,'quiet','plain'),(0,'assist','A'),
            (0,'assist','D'),(6,'release','structured'),(6,'sustain','structured')]
        for name,items in [('preflight',cases),('sensorcheck',more)]:
            r=runset(name,[job(i,p,l,group=name) for i,p,l in items],FILES+['src/preflight.py'])
            for row in r:
                assert row['obs_count'] and row['request_start']>=row['opening']
            pairs=verify_pairs(r)
            assert pairs
            save('delivery/'+name+'.gate.json',dict(at=now(),pairs=pairs,strict=sum(x['pass_strict'] for x in r)))

