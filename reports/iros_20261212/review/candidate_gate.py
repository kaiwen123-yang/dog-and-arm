"""Pure offline D003 decision table. No worker, queue write, training, simulator, or hardware.
Input rows are normalized by a future evidence verifier, not trusted raw controller reports.
"""
import json,hashlib,sys,collections,itertools,math
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parent/'IROS-腿臂协同开门'/'训练协同'
CONTROL=('A','B','C','AB','AC','BC','ABC')
def load(path):return json.loads(path.read_bytes())
def frozen():
    b=T/'续研'/'D002核验.json'
    if hashlib.sha256(b.read_bytes()).hexdigest()!='ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909':raise ValueError('source changed')
    data=load(b)['panels']
    base={}
    for name in ('reg1','newpanel'):
        for v in data[name]['rows']:
            if not v['task'].startswith('pull') or v['job']['controller']!='K':continue
            key=(v['root'],v['task'],v['job']['load'])
            base[key]=dict(origin=name,key=v['key'],trace=v['trace'],full=v['full'],early=v['entry']['early'],violations=v['cause'] or [])
    if len(base)!=12 or sum(v['full'] for v in base.values())!=6:raise ValueError('bad K panel')
    return base
def plan():
    base=frozen()
    control=load(T/'decision.json')
    return dict(archival=True,dispatch=False,schedule=None,observed_revision=control['revision'],state=control['action'],
        keys=['root','task','load','arm'],K=[dict(root=r,task=t,load=l,**v) for (r,t,l),v in sorted(base.items())],
        pending=[dict(root=r,task=t,load=l,arm=a,K_trace=v['trace']) for (r,t,l),v in sorted(base.items()) for a in CONTROL])
def select(rows,paused=True):
    """Simulate eligibility after a separate verifier has authenticated each input."""
    if paused:return dict(decision='hold',dispatch=False)
    base=frozen()
    expected=set((*k,a) for k in base for a in CONTROL)
    seen={}
    for r in rows:
        key=tuple(r[k] for k in ('root','task','load','arm'))
        if key not in expected:raise ValueError('foreign row')
        if key in seen and seen[key]!=r:raise ValueError('conflicting duplicate')
        if r.get('K_trace')!=base[key[:3]]['trace']:raise ValueError('wrong K')
        for k in ('verified','prefix_equal','fixed_configuration'):
            if r.get(k) is not True:raise ValueError('unverified '+k)
        for k in ('full','early','changed_applied'):
            if type(r.get(k)) is not bool:raise ValueError(k)
        if not isinstance(r.get('violations'),list) or not all(type(x) is str for x in r['violations']):raise ValueError('violations')
        if r['full'] and r['violations']:raise ValueError('inconsistent full and violations')
        if not r['changed_applied'] and r['full']!=base[key[:3]]['full']:raise ValueError('outcome changed without command change')
        seen[key]=r
    if len(seen)!=84:return dict(decision='incomplete',missing=len(expected-set(seen)),dispatch=False)
    scores={}
    for a in CONTROL:
        gain=loss=new=changed=0
        for k,b in base.items():
            r=seen[(*k,a)]
            gain+=int(r['full'] and not b['full'])
            loss+=int(b['full'] and not r['full'])
            changed+=int(r['changed_applied'])
            new+=int(bool(set(r['violations'])-set(b['violations'])) or (r['early'] and not b['early']))
        scores[a]=dict(saved=gain,lost=loss,new_adverse=new,changed=changed,eligible=(gain>=1 and loss==new==0))
    ids=[a for a,v in scores.items() if v['eligible']]
    ids.sort(key=lambda a:(-scores[a]['saved'],len(a),CONTROL.index(a)))
    return dict(decision='conditional_panel' if ids else 'no_candidate',selected=ids[0] if ids else None,scores=scores,dispatch=False)
def selftest():
    # Constructed fixtures, never research results.
    from copy import deepcopy
    p=plan()
    base=frozen();rows=[]
    for k in p['pending']:
        b=base[k['root'],k['task'],k['load']]
        rows.append(dict(**k,full=b['full'],early=b['early'],violations=b['violations'],verified=True,prefix_equal=True,fixed_configuration=True,changed_applied=False))
    assert select(rows)['decision']=='hold'
    assert select(rows[:-1],False)['missing']==1
    assert select(rows+[rows[0]],False)['decision']=='no_candidate'
    data=deepcopy(rows)
    def setgain(a,count):
        choices=[r for r in data if r['arm']==a and not r['full']]
        for r in choices[:count]:r.update(full=True,violations=[],changed_applied=True)
    for a in ('ABC','C','A','BC'):setgain(a,1)
    assert select(data,False)['selected']=='A'
    setgain('ABC',1);assert select(data,False)['selected']=='ABC'
    next(r for r in data if r['arm']=='ABC' and not r['early']).update(early=True)
    assert select(data,False)['selected']=='A'
    next(r for r in data if r['arm']=='A' and base[r['root'],r['task'],r['load']]['full']).update(full=False,changed_applied=True)
    assert select(data,False)['selected']=='C'
    for override in (dict(arm='X'),dict(verified=False),dict(prefix_equal=False),dict(fixed_configuration=False),dict(K_trace='other'),dict(violations=['invalid'],full=True),dict(early=1),dict(changed_applied=False,full=not rows[0]['full']),dict(changed_applied=True)):
        try:select(rows+[dict(rows[0],**override)] if override==dict(changed_applied=True) else [dict(rows[0],**override)]+rows[1:],False)
        except ValueError:continue
        raise AssertionError(override)
    return '16 synthetic checks passed, 0 physics, 0 dispatch'
if __name__=='__main__':
    if '--test' in sys.argv:print(selftest())
    else:print(json.dumps(plan(),ensure_ascii=False,indent=2))
