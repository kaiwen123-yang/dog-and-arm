"""Measured old 32-cell score matrix. D54 standard input, no control or simulation code."""
from pathlib import Path as P
import json
def read(p):return json.loads(p.read_bytes())
profiles=['quiet','sustain','release','reverse'];methods=['joint3','admit','shear4']
def row(m,i,p):
    root=P('../iros-dynamic-20261216')if m=='joint3'else P('.')
    return read(root/'receipts'/f'{m}-pull60-{i}-both-{p}-p6.json')
cases=[]; clocks=[]
for i in range(901,909):
    current=[]
    for p in profiles:
        group=[row(m,i,p)for m in methods]
        a=group[0]
        assert all(x['initial']==a['initial']and x['case']['env']==a['case']['env']for x in group)
        vals=[dict(strict=x['pass_strict'] and not x['off_fingers'],full=x['pass_strict'],miss=x['off_fingers'],reason=x['failure'],
            deg=x['door_deg'],N=x['peak_N'],mm=x['tcp_mm'],duration=x['open_steps']*.002,physical=x['physical_sha'],prefix=x['prefix'],
            arm=x['group'],branch_reached=x['branch']is not None,gate=x.get('recovery_trigger'))for x in group]
        current.append(group)
        cases.append(dict(profile=p,slot=i,values=vals))
    for j,m in enumerate(methods):
        v=[g[j]for g in current]
        assert len({x['prefix'] for x in v})==1
        assert all(x['branch']==v[1]['branch'] for x in v[1:])
        if not v[1]['branch']:assert len({x['digest']for x in v[1:]})==1
        clocks.append(dict(slot=i,arm=m,before_load=.002*v[1]['case']['env']['onset'],cut=.002*v[1]['off_tick'],reached=bool(v[1]['branch'])))
score={}
for js in [(0,2),(0,1,2)]:
    full=[sum(d['values'][j]['strict']for d in cases)for j in js]
    oracle=sum(max(sum(q['values'][j]['strict'] for q in cases if q['slot']==i)for j in js)for i in range(901,909))
    conditional=sum(any(q['values'][j]['strict']for j in js)for q in cases)
    score['+'.join(methods[j] for j in js)]=dict(sum=full,by_root=oracle,by_condition=conditional)
print(json.dumps(dict(methods=methods,cases=cases,profiles=profiles,clocks=clocks,score=score),indent=1,allow_nan=False))
