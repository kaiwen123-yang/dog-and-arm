"""Read-only trace loader for D006. No controller, renderer or simulator.

Usage: python -B "$G/src/n6_check.py" job:id [otherjob:id] [--exact]
Supports D005:job:id as a read-only comparator to an unchanged D005 episode.
"""
import json
import hashlib
import os
from pathlib import Path
import re
import sys
import numpy as np
from native5_check import load as old_load,read,sha,arrays,same,first
from fresh2_precision import compare
from fresh_check import grade

G=Path(os.environ['G']).resolve()
F=Path(os.environ['F']).resolve()


def merge(a,prefix):
    # D005 predecessors had no roll feature and can have a shorter diagnostic
    # record. Zero padding is for display only, not learned estimator features.
    if 'roll' not in prefix:prefix['roll']=np.zeros(len(prefix['applied']))
    assert set(a)==set(prefix)
    for k,v in prefix.items():
        if k in ('qpos','qvel'):
            assert same(v[-1],a[k][0]),k
            v=v[:-1]
        if k=='aux' and v.shape[1]!=a[k].shape[1]:
            width=a[k].shape[1]
            v=np.pad(v,((0,0),(0,max(0,width-v.shape[1]))))[:,:width]
        a[k]=np.concatenate((v,a[k]))
    return a


def validate(meta,r,a):
    scene=meta['scene']
    payload=json.dumps([scene['side'],scene['goal'],scene['perturbation']],sort_keys=True,separators=(',',':'))
    assert hashlib.sha256(payload.encode()).hexdigest()==r['root']==meta['root']
    assert r['task']==meta['task'] and r['load']==meta['load']
    c,u,f,l,s,v=[a[k] for k in ('control','applied','signals','low','sensor','wheel')]
    n,m=len(u),len(f)
    assert len(c)==len(s)==len(l)==len(a['aux'])==len(a['roll'])==r['decisions']==n
    assert len(v)==len(a['drive'])==r['steps']==m and (n-1)*10<m<=n*10
    assert len(a['qpos'])==len(a['qvel'])==n+1
    assert same(c[:,0],np.arange(n)) and same(c[:,1],f[::10,0])
    assert same(c[:,-9:].astype('f'),u) and same(l[:,-7:],u[:,2:])
    assert same(s[1:,52:75],l[:-1,46:]) and same(l[:,30:46].clip(-1,1).astype('f'),l[:,46:62])
    assert same(f[:,17],v[:,12:16].all(1))
    assert same(a['exposure'][:,0],np.arange(r['frames'])*5)
    assert np.allclose(np.linalg.norm(f[:,14:17],axis=1),f[:,1],atol=1e-9,rtol=1e-9)
    assert np.allclose(np.linalg.norm(f[:,8:11],axis=1),f[:,2],atol=1e-9,rtol=1e-9)
    assert abs(f[:,1].max()-r['peak'])<1e-9
    assert len(r['event_log'])==r['events'] and r['full']==(r['events']==12 and not r['failure'])
    start=0
    for i,e in enumerate(r['event_log']):
        stop=e['end_step']
        assert stop>start and (f[start:stop,0]==i).all()
        start=stop
    assert (f[start:,0]==r['events']).all()
    if r['failure']:assert r['first_failure']['step']==m
    if not r['truncated']:
        # Do not impose a previous controller's force gate. Only the native
        # event durations, camera clock and physical limits are inherited.
        grade(dict(r,cfg={}),a,meta['task'])
    return True


def load(label):
    assert __debug__
    if label.startswith('D005:'):
        meta,r,a=old_load(label[5:])
        a['roll']=np.zeros(r['decisions'])
        validate(meta,r,a)
        return meta,r,a
    label=label.removeprefix('D006:')
    assert re.fullmatch(r'[a-zA-Z0-9_-]+:[a-zA-Z0-9_-]+',label)
    name,ident=label.split(':')
    d=G/'jobs'/name
    receipt=read(G/'receipts'/(name+'.json'))
    issued=read(d/'issued.json')
    assert receipt['issued_sha']==sha(d/'issued.json') and receipt['result_sha']==sha(d/'result.json')
    result=read(d/'result.json')
    spec=read(d/'spec.json')
    meta=result['meta']
    assert result['decision_sha']==issued['decision_sha']==meta['decision']==sha(G/'src/decision.json')
    assert result['spec_sha']==issued['spec_sha']==sha(d/'spec.json')
    wave=G/'plans'/issued['wave']
    assert sha(wave)==issued['wave_sha'] and read(wave)['tasks'][name]==spec
    assert issued['sources']==read(wave)['sources']
    assert result['key']==name and result['source']==meta['source']==spec['source']
    assert meta==read(d/'native_plan.json')
    assert receipt['physics_steps']==result['physics_steps']==result['shared_steps']+sum(x['physics_steps'] for x in result['rows'])
    assert [x['id'] for x in result['rows']]==[x['id'] for x in spec['candidates']]
    r=read(d/ident/'result.json')
    assert r in result['rows'] and r['id']==ident and r['mode']==spec['mode']
    assert dict(r['cfg'],id=ident) in spec['candidates']
    assert r['steps']==r['physics_steps']+r['origin']
    a=arrays(d/ident/'trace.npz',r['trace'])
    if spec['mode']=='fork':
        q=Path(result['prefix_origin']).resolve()
        assert q.parent.parent in (F/'jobs',G/'jobs') and q.name=='prefix'
        block=read(q/'result.json')
        assert block==result['shared'] and block['steps']==r['origin']==block['tick']*10
        assert block['meta']==dict(meta,decision=sha(q.parent.parent.parent/'src/decision.json'))
        assert result['shared_steps']+result['reused_steps']==r['origin'] and not r['from_zero']
        if spec.get('prefix_from'):
            assert str(q)==read(d/'prefix.json')['path'] and result['shared_steps']==0
        a=merge(a,arrays(q/'trace.npz',block['trace']))
    else:
        assert r['from_zero'] and r['origin']==0 and result['shared'] is None
    validate(meta,r,a)
    assert r['clean_full']==(r['full'] and not r['early'])
    return meta,r,a


def pair(left,right,exact=False):
    ma,ra,a=load(left)
    mb,rb,b=load(right)
    for k in ('scene','root','load','task','arm','scale','params','friction','damping','phase'):
        assert ma[k]==mb[k],k
    delta=compare(a,b)
    if exact:
        assert not delta['changed'] and ra['events']==rb['events'] and ra['failure']==rb['failure']
    return dict(left=left,right=right,root=ma['root'],task=ma['task'],load=ma['load'],
                events=[ra['events'],rb['events']],full=[ra['full'],rb['full']],
                early=[ra['early'],rb['early']],truncated=[ra['truncated'],rb['truncated']],
                from_zero=[ra['from_zero'],rb['from_zero']],physics_steps_added=0,**delta)


if __name__=='__main__':
    labels=[x for x in sys.argv[1:] if x!='--exact']
    if len(labels)==1:
        meta,r,_=load(labels[0])
        result=dict(verified=True,physics_steps_added=0,root=meta['root'],row=r)
    else:
        assert len(labels)==2
        result=pair(*labels,exact='--exact' in sys.argv)
    print(json.dumps(result,allow_nan=False))
