"""Read-only D002 recovery audit. No renderer, dynamics or control calls."""
import argparse
from collections import Counter
from pathlib import Path
import json,hashlib
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check(path,key,job,plan_sha):
    r=read(path/'result.json')
    assert r['key']==key and r['job']==job
    assert read(path/'issued.json')['plan']==plan_sha==r['plan']
    assert sha(path/'trace.npz')==r['trace']
    with np.load(path/'trace.npz',allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    sensor,x,u,sig,h=[a[k] for k in ('sensor','control','applied','signals','aux')]
    d=r['detail']
    n,steps=len(u),len(sig)
    assert n==r['decisions']==r['hidden_invariance']==len(h)==len(x)==len(sensor)
    assert steps==r['steps'] and (n-1)*10<steps<=10*n
    assert n+1==len(a['qpos'])==len(a['qvel'])
    assert all(np.isfinite(z).all() for name,z in a.items() if name!='image_sha')
    assert np.array_equal(x[:,0],np.arange(n)) and np.array_equal(x[:,0],h[:,0])
    assert np.array_equal(u,x[:,-9:].astype('f'))
    assert np.array_equal(sensor[1:,68:75],u[:-1,2:])
    # The sensor matrix is float32. Compare the exact representable tick, not a float64 approximation.
    assert np.array_equal(sensor[:,-2],(np.arange(n)*.02).astype(sensor.dtype))
    assert len(a['exposure'])==r['frames']==len(a['image_sha'])
    assert np.array_equal(a['exposure'][:,0],np.arange(r['frames'])*5)
    assert np.array_equal(x[:,1],sig[::10,0])
    assert len(r['event_log'])==r['events']<=12 and not r['oracle']
    assert (r['events']==12 and not r['failure'])==r['full']
    assert r['full'] or r['first_failure']['step']==steps
    for j,event in enumerate(r['event_log']):
        assert sig[event['end_step']-1,0]==j
    loaded=(sig[:,0]==4)|(sig[:,0]==5)
    if r['full']:
        assert np.all(sig[loaded,2]<=.005) and np.all(sig[loaded,1]<=6.)
    k=d['trigger']
    assert d['mode']==job['mode'] and d['fault']==job.get('fault')
    assert d['permit']==(r['entry'] or {}).get('tick')
    fields=('permit','injected','trigger','anchor_tick','goals','start_return','cleared',
            'remeasured','accepted','retry','locked','lock_reason')
    out={p:d[p] for p in fields}
    out.update(task=r['task'],root=r['root'],full=r['full'],events=r['events'],
               failure=r['failure'],steps=steps,decisions=n,frames=r['frames'])
    if d['injected'] is not None:
        assert d['injected']==d['permit']+d['fault'] and h[d['injected'],2]==1
    if k is None:
        assert not d['locked'] and d['retry'] is None
        return out,a
    assert k>0 and np.array_equal(u[k],np.r_[0.,0.,u[k-1,2:]])
    last=d['retry'] if d['retry'] is not None else n
    assert np.all(u[k:last,:2]==0.) and np.all(u[k:last,8]==u[k-1,8])
    arm_step=np.max(abs(np.diff(u[k-1:last,2:8],axis=0)),axis=1)
    assert np.max(arm_step)<=.0250001
    moving=np.flatnonzero(arm_step>0)+k
    if len(moving):
        assert np.all(h[moving,13]==1) and np.all(h[moving,14]==1) and not np.any(h[moving,15])
        assert np.all(h[moving,9]>.055) and np.all(h[moving,10]>.07)
        assert np.all(abs(h[moving,11])<.01) and np.all(abs(h[moving,12]-h[moving,10])<.004)
        assert moving[-1]<k+100
        for t in moving:
            assert np.all(h[t-10:t+1,29]==1)
    raw=sig[10*k:last*10]
    out.update(estimated_tcp_mm=h[k,9]*1000,true_tcp_mm=sig[k*10,2]*1000,
               jaw_mm=h[k,10]*1000,jaw_rate_mm_s=h[k,11]*1000,free=bool(h[k,13]),
               tracking=bool(h[k,14]),risk=bool(h[k,15]),motion_ticks=len(moving),
               recovery_contact_substeps=int(np.count_nonzero(raw[:,18]>.01)),
               recovery_unsupported_substeps=int(np.count_nonzero(raw[:,17]==0.)),
               hold_to_end_ms=2*(steps-10*k))
    if d['lock_reason']=='load_unresolved':
        t=next(e['tick'] for e in d['events'] if e['reason']=='load_unresolved')
        out.update(load_unknown_tick=t,unknown_jaw_mm=h[t,10]*1000,
                   unknown_jaw_rate_mm_s=h[t,11]*1000,unknown_tcp_mm=h[t,9]*1000)
        assert np.all(u[t:,2:]==u[t-1,2:])
    c=d['cleared']
    if c is not None:
        assert k<c<k+100 and h[c,13]==1 and h[c,14]==1 and h[c,19]==1
        assert h[c,9]>.100 and h[c,9]>h[k,9]+.005
        out.update(clear_after=c-k,clear_true_tcp_mm=sig[10*c,2]*1000,
                   clear_true_gain_mm=(sig[10*c,2]-sig[10*k,2])*1000,
                   clear_proxy_mm=h[c,9]*1000)
    if d['accepted'] is not None:
        b,t=d['remeasured'],d['accepted']
        assert c<b<t and t-b>=51 and h[t,5]==h[t,7]==1
        assert d['recheck_frames']>=3 and d['verify_frames']>=11
        # Check fresh frame labels separately from all prediction-only ticks.
        frames=np.flatnonzero(h[:,5])
        req=frames[(frames>b)&(frames<=t)][-11:]
        assert len(req)==11 and np.all(h[req,7]==1) and np.all(np.diff(req)==5)
        assert np.all(abs(h[t-50:t+1,27])<.005) and np.all(abs(h[t-50:t+1,28])<np.deg2rad(.5))
        assert np.all(np.linalg.norm(x[t-50:t+1,8:10],axis=1)<.006)
        assert np.all(abs(np.arctan2(x[t-50:t+1,10],x[t-50:t+1,11]))<np.deg2rad(.65))
        out.update(verify_true_station_mm=sig[10*t,4]*1000,verify_true_yaw_deg=sig[10*t,5])
    if d['retry'] is not None:
        t=d['retry']
        assert t==d['accepted']+1 and max(abs(u[t,2:8]-u[t-1,2:8]))<.0250001
        assert h[t,20]==1 and u[t,8]>=u[t-1,8]
    return out,a


def paired(first,second):
    a,x=first
    b,y=second
    k=a['trigger']
    assert a['root']==b['root'] and k==b['trigger'] and a['injected']==b['injected']
    stop=k+1 if k is not None else a['decisions']
    for key,bound in [('qpos',stop+1),('qvel',stop+1),('applied',stop),('control',stop),
                      ('signals',stop*10),('sensor',stop),('aux',stop-1 if k is not None else stop),
                      ('image_sha',(stop+4)//5),('exposure',(stop+4)//5)]:
        assert np.array_equal(x[key][:bound],y[key][:bound]),(key,stop)
    common=min(a['decisions'],b['decisions'])
    ix=np.flatnonzero((x['applied'][:common]!=y['applied'][:common]).any(axis=1))
    if k is None:
        assert a['steps']==b['steps'] and len(ix)==0
    return dict(task=a['task'],root=a['root'],trigger=k,paired_prefix_decisions=stop,
                first_applied_difference=int(ix[0]) if len(ix) else None,
                rescued=bool(b['full'] and not a['full']),degraded=bool(a['full'] and not b['full']))


def audit(folder,partial=False):
    folder=Path(folder)
    plan=read(folder/'plan.json')
    digest=sha(folder/'plan.json')
    group,details,pairs={}, {},[]
    for key,job in plan['jobs'].items():
        if partial and not (folder/key/'result.json').exists():
            continue
        result=check(folder/key,key,job,digest)
        group.setdefault((job['scene'],job['load'],job.get('fault')),{})[job['mode']]=result
        details[key]=result[0]
    for g in group.values():
        if 'hold' in g and 'recover' in g:
            pairs.append(paired(g['hold'],g['recover']))
    arms={}
    for mode in ('hold','recover'):
        rows=[v for k,v in details.items() if plan['jobs'][k]['mode']==mode]
        arms[mode]=dict(planned=sum(j['mode']==mode for j in plan['jobs'].values()),n=len(rows),
                       full=sum(x['full'] for x in rows),no_trigger=sum(x['trigger'] is None for x in rows),
                       triggered_E12=sum(x['trigger'] is not None and x['full'] for x in rows),
                       recovered_E12=sum(x['retry'] is not None and x['full'] for x in rows),
                       locked=sum(x['locked'] for x in rows),
                       reasons=dict(Counter(x['lock_reason'] for x in rows if x['locked'])),
                       **{field:sum(x[field] is not None for x in rows) for field in
                          ('permit','trigger','start_return','cleared','remeasured','accepted','retry')},
                       **{f'E{i}':sum(x['events']>=i for x in rows) for i in (2,3,4,5,6,7,12)})
    return dict(plan=digest,planned=len(plan['jobs']),done=len(details),arms=arms,
                steps=sum(x['steps'] for x in details.values()),pairs=pairs,details=details)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--brief',action='store_true')
    args=parser.parse_args()
    result=audit(args.folder,args.partial)
    if args.brief:
        result.pop('details')
    print(json.dumps(result,allow_nan=False,default=lambda x:x.item()))
