"""Independent, immutable phases sharing the same D54 physics. No job wall timeout."""
from program import *
import factor as f
from factor import ROOT,fcntl,os,time,shutil
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from collections import defaultdict
BASE=ROOT.parent/'iros-dynamic-20261216'
def getold(task,slot,prof,g='joint3'):
    return read(BASE/'receipts'/f'{g}-{task}-{slot}-both-{prof}-p6.json')
def core(c):return c['env']['slot'],c['profile']
def randomize(c,k,shift,mag,late=False):
    rng=Random(108717777+k)
    u=lambda a,b:round(rng.uniform(a,b),7)
    e=dict(slot=k,split='progress_development',mass_scale=u(.80,1.57),friction_Nm=u(.26,1.17),
       damping_Nms=u(.21,.62),wheel_mu=u(.77,1.18),finger_mu=u(.80,1.14),dx=u(-.014,.014),dy=u(-.014,.014),
       yaw_deg=u(-1.75,1.75),torque_Nm=round(mag+u(-.045,.045),7),
       onset=10*round(50*(shift+u(-.13,.13))),ramp=10*rng.randint(5,18),duration=10*rng.randint(49,95),
       slow_fall=10*rng.randint(39,96),delay=(k-1)%4,blind_sensor_seed=49211600+k,sigma_N=u(.03,.12),bias_N=u(-.11,.11))
    return dict(c,env=e)
def writeplan(path,a):
    if path.exists():assert read(path)==json.loads(json.dumps(a)),('changed plan',path)
    else:save(path,a)
def cap(prev,active,ceiling):
    cur,r=f.limit_raw(prev,active)
    cpu,mem,io=r['pressure']
    if P('HOLD').exists() or r['anon']>=86 or mem>.5 or io>3 or r['free_GiB']<60:r['cap']=0
    else:
        r['cap']=min(ceiling,max(1 if cpu>15 else 2 if cpu>7 else 3,r['cap']))
    return cur,r
def commoncheck(r):
    assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
    if r['profile']=='quiet':assert not r['applied_peak_Nm']
    if r['env'] in range(901,925):
        a=getold(r['task'],r['env'],r['profile'])
        assert a['case']['env']==r['case']['env'] and all(a[k]==r[k] for k in ['initial','opening','prefix'])
def compare(rows):
    part=defaultdict(list);post=defaultdict(list)
    for r in rows:
        part[r['env']].append(r)
        if r['profile']!='quiet':post[(r['env'],r['group'])].append(r)
    for v in part.values():
        assert all(all(q[k]==v[0][k] for k in ['initial','opening','prefix','task'])and q['case']['env']==v[0]['case']['env'] for q in v)
    for v in post.values():
        if len(v)>1:
            assert all(q['branch']==v[0]['branch'] for q in v)
            if v[0]['branch'] is None:assert len({q['digest']for q in v})==1
    return dict(roots=len(part),received=len(rows),by_group={g:dict(n=len(a),full=sum(x['pass_strict'] for x in a),
        strict=sum(x['pass_strict'] and not x['off_fingers'] for x in a),steps=sum(x['steps']for x in a))
        for g in sorted({x['group']for x in rows}) for a in [[x for x in rows if x['group']==g]]})
def lane(tag,ctrl,panels,extra,workers,check=commoncheck,hook=None):
    integrity()
    assert read('delivery/pin.verified.json')['count']==6
    files=list(dict.fromkeys(FULL+['src/lanes.py']+['src/'+n+'.py'for n in extra]))
    assert len({key(c)for v in panels.values()for c in v})==sum(map(len,panels.values()))
    with P(tag+'.lock').open('a')as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot(ctrl)
        if hook:hook()
        ver,sources=pool.stamp(files)
        for name,jobs in panels.items():
            assert name.startswith(tag)
            writeplan(P('delivery/'+name+'.plan.json'),dict(stage=name,build=ver,sources=sources,jobs=jobs))
        writeplan(P('delivery/'+tag+'.registry.json'),dict(sizes={k:len(v)for k,v in panels.items()},build=ver))
        print(now(),'locked',tag,ver,{k:len(v)for k,v in panels.items()},flush=True)
        f.limit_raw=f.limit
        def allocate(prev,active):return cap(prev,active,workers)
        def record(path,data):save(tag+'.status.json'if str(path)=='status.json'else path,data)
        def factory(*args,**kwargs):return ProcessPoolExecutor(max_workers=workers)
        allrows=[]
        with patch.object(f,'limit',allocate),patch.object(f,'save',record),patch.object(f,'ProcessPoolExecutor',factory):
            for name,jobs in panels.items():
                assert pool.stamp(files)[0]==ver
                group=wave(name,jobs,files,check)
                a=compare(list(group.values()))
                save('delivery/'+name+'.score.json',a)
                print(now(),name,a,flush=True)
                allrows+=list(group.values())
        result=compare(allrows)
        save('delivery/'+tag+'.done.json',dict(result,build=ver,at=now(),phases=list(panels)))
