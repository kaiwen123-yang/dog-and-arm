"""Offline study design. This file never schedules a job, trains or steps physics.
Usage: python -B design.py ../balance_plan.json > design.json
"""
from hashlib import sha256
from itertools import product
from pathlib import Path
from collections import Counter
import json,sys

def encode(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()

def identifier(c):
    return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])

def signed_progress(initial,target,actual):
    if initial==target:raise ValueError("already at target, evaluate hold separately")
    d=1 if target>initial else -1
    q=d*(actual-initial)/abs(target-initial)
    return min(1.,max(0.,q)),d*(target-actual)

def matrix(source,summary):
    digest=sha256(source).hexdigest()
    assert digest=='63d2524908da28c16ed3f4f850f8b9ea51f949013f8ebd247a63b9400cb3a282'
    plan=json.loads(source)
    original={identifier(c):c for group in plan.values() for c in group}
    assert len(original)==56
    entries={}; envs=set(); counts=Counter()
    for k,c in original.items():
        if not c['balance']:continue
        i=c['env']['slot']
        assert (c['task'],i) not in envs
        envs.add((c['task'],i))
        assert c['profile']=='quiet' and c['law']=='p6' and not c['path']
        assert (c['length'],c['task']) in ((-.06,'pull60'),(.035,'push25'))
        cells=[(.4,w,z) for w,z in product([False,True],repeat=2)]
        if i in range(401,413) or i in range(501,513):cells.extend([(0.,False,False),(0.,True,True)])
        for u,w,z in cells:
            val=int(u*100)
            code=f'cmp{val:02d}w{int(w)}p{int(z)}'
            j=dict(c,balance=u,wheels=w,posture=z,group=code)
            assert all(j[f]==c[f] for f in c if f not in ('balance','wheels','posture','group'))
            name=identifier(j)
            same=next((tag for tag,data in original.items() if dict(data,group=code)==j),None)
            assert name not in entries
            goal='reuse_if_verified' if same else 'missing_dense_cell'
            counts[goal]+=1
            entries[name]=dict(base=k,changes={f:j[f] for f in ['balance','wheels','posture','group']},
                original=same,status=goal,expected_input_sha256=sha256(encode(j)).hexdigest())
    assert len(envs)==44 and len(entries)==224 and counts=={'reuse_if_verified':56,'missing_dense_cell':168}
    assert {x['original'] for x in entries.values() if x['original']}==set(original)
    check=[k for k,c in original.items() if c['balance']==.4 and (
        c['env']['slot'] in [93,208,403,411,510] or c['task']=='push25')]
    assert len(check)==6
    oracle=[]
    for pair in summary['pairs']:
        for key in ['pass_full','pass_both']:
            s=pair[key]; any_pass=s['A']+len(s['gain'])
            assert any_pass==s['B']+len(s['loss'])
            oracle.append(dict(A=pair['A'],B=pair['B'],measure=key,
                best_single=max(s['A'],s['B']),best_per_case=any_pass,
                extra_cases=any_pass-max(s['A'],s['B'])))
    assert [v['extra_cases'] for v in oracle]==[0,0,0,0,0,1]
    tiers=[]
    for phase,n in [('development',8),('unseen',32)]:
        tasks=['push15','push25','pull60']
        loads=['quiet','sustain','release','reverse']
        policies=['station_feedback','fixed_path_feedback','geometric_trigger','contact_trigger','motion_only_trigger']
        tiers.append(dict(phase=phase,n_per_task=n,task=tasks,profiles=loads,policies=policies,
            cells=n*len(tasks)*len(loads)*len(policies),root_blocks=n*len(tasks)))
    return dict(state='proposal_only',launched=0,training=False,base_sha256=digest,
        reference_tree='a5f0952e902685eb34f3a678d927ac465cc48936',
        expected_build='f1e56b07b52c1a9ee678fb7f048109c9f3efe7bc0eb9284d95a6c7cde45430b8',
        replay_checks=check,counts=dict(counts),archive_oracle=oracle,conditional_panels=tiers,
        closing_interface_checks={'rising':signed_progress(0,60,45),'falling':signed_progress(60,0,15),
            'overshoot':signed_progress(60,0,-1),'rebound':signed_progress(60,0,18)},cells=entries)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    here=Path(__file__).parent
    d=matrix(Path(sys.argv[1]).read_bytes(),json.loads((here/'audit/paired_audit.json').read_bytes()))
    assert d['closing_interface_checks']=={'rising':(.75,15),'falling':(.75,15),'overshoot':(1.,-1),'rebound':(.7,18)}
    print(json.dumps(d,ensure_ascii=False,indent=1,sort_keys=True))
