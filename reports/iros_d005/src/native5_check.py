"""Read-only comparison. Usage: python -B native5_check.py [--exact] job:id job:id

With --exact require equal parameters and identical physical histories as far as
both were actually run. A shorter E7 screen only validates the common history.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import numpy as np

F=Path(os.environ['F'])


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arrays(p,digest):
    assert sha(p)==digest
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def same(a,b):
    return np.array_equal(a,b,equal_nan=(a.dtype.kind=='f' and b.dtype.kind=='f'))


def load(label):
    assert re.fullmatch(r'[A-Za-z0-9_-]+:[A-Za-z0-9_-]+',label)
    name,tag=label.split(':')
    d=F/'jobs'/name
    receipt=read(F/'receipts'/(name+'.json'))
    assert receipt['issued_sha']==sha(d/'issued.json') and receipt['result_sha']==sha(d/'result.json')
    result=read(d/'result.json')
    assert result['spec_sha']==read(d/'issued.json')['spec_sha']==sha(d/'spec.json')
    assert result['meta']==read(d/'native_plan.json')
    assert result['physics_steps']==result['shared_steps']+sum(row['physics_steps'] for row in result['rows'])
    row=read(d/tag/'result.json')
    assert row['id']==tag and row in result['rows']
    a=arrays(d/tag/'trace.npz',row['trace'])
    if result['mode']=='fork':
        shared=read(d/'prefix/result.json')
        assert shared==result['shared'] and shared['steps']==row['origin']
        prefix=arrays(d/'prefix/trace.npz',shared['trace'])
        for k,u in prefix.items():
            if k in ('qpos','qvel'):
                assert same(u[-1],a[k][0]),k
                u=u[:-1]
            a[k]=np.concatenate((u,a[k]))
    n,m=row['decisions'],row['steps']
    c,s,u,f=a['control'],a['sensor'],a['applied'],a['signals']
    assert n==len(u)==len(c)==len(s)==len(a['low'])==len(a['aux'])
    assert (n-1)*10<m<=n*10 and m==len(a['wheel'])==len(f)==len(a['drive'])
    assert len(a['qpos'])==len(a['qvel'])==n+1
    assert same(c[:,0],np.arange(n)) and same(c[:,1],f[::10,0])
    assert same(c[:,-9:].astype('f'),u) and same(u[:,2:],a['low'][:,-7:])
    assert same(s[1:,52:75],a['low'][:-1,-23:]) and same(f[:,17],a['wheel'][:,12:16].all(1))
    assert np.allclose(np.linalg.norm(f[:,14:17],axis=1),f[:,1],atol=1.e-9,rtol=1.e-9)
    assert np.allclose(np.linalg.norm(f[:,8:11],axis=1),f[:,2],atol=1.e-9,rtol=1.e-9)
    assert len(row['event_log'])==row['events']
    assert row['full']==(row['events']==12 and row['failure'] is None)
    start=0
    for j,ev in enumerate(row['event_log']):
        stop=ev['end_step']
        assert start<stop and (f[start:stop,0]==j).all()
        start=stop
    assert (f[start:,0]==row['events']).all()
    if row['full']:
        load=f[np.isin(f[:,0],[4,5])]
        assert load[:,2].max()<=.005 and load[:,1].max()<=6 and start==m
    if row['failure']: assert row['first_failure']['step']==m
    return result['meta'],row,a


def first(a,b):
    n=min(len(a),len(b))
    idx=np.flatnonzero((a[:n]!=b[:n]).any(axis=1))
    return int(idx[0]) if len(idx) else None


def pair(left,right,exact=False):
    ma,ra,a=load(left)
    mb,rb,b=load(right)
    assert ma==mb
    n=min(ra['decisions'],rb['decisions'])
    m=min(ra['steps'],rb['steps'])
    if exact: assert ra['cfg']==rb['cfg']
    change={}
    for key,col in [('base',slice(0,2)),('arm',slice(2,8)),('jaw',slice(8,9))]:
        change[key]=first(a['applied'][:,col],b['applied'][:,col])
    change['leg']=first(a['low'][:,-23:-11],b['low'][:,-23:-11])
    change['wheel']=first(a['low'][:,-11:-7],b['low'][:,-11:-7])
    change['drive_2ms']=first(a['drive'],b['drive'])
    change['physical_state']=first(a['qpos'],b['qpos'])
    k=min([n]+[v for key,v in change.items() if key not in ('drive_2ms','physical_state') and v is not None])
    if exact:
        assert k==n
        assert ra['steps']==rb['steps'] or ra['truncated'] or rb['truncated']
    for key in ('signals','wheel','drive','applied','qpos','qvel','sensor','control','image_sha','exposure'):
        x,y=a[key],b[key]
        if key in ('image_sha','exposure'):
            count=int((a['exposure'][:,0]<=k).sum())
        elif key in ('signals','wheel','drive'): count=min(10*k,m)
        elif key in ('qpos','qvel'): count=k+1
        elif key=='sensor': count=min(n,k+1)
        else: count=k
        assert same(x[:count],y[:count]),(left,right,key,k)
    return dict(left=left,right=right,task=ma['task'],root=ma['root'],load=ma['load'],
                matched_decisions=k,matched_steps=min(m,k*10),first_difference=change,
                full=[ra['full'],rb['full']],events=[ra['events'],rb['events']],
                from_zero=[ra['from_zero'],rb['from_zero']],truncated=[ra['truncated'],rb['truncated']],
                identical_complete=bool(k==n and ra['steps']==rb['steps'] and not (ra['truncated'] or rb['truncated'])),
                physics_steps=0,training_updates=0)


if __name__=='__main__':
    args=sys.argv[1:]
    print(json.dumps(pair(*[x for x in args if x!='--exact'],exact='--exact' in args),allow_nan=False))
