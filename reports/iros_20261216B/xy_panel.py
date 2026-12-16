"""Eight new push roots. Freeze both arms before all forward simulations. No gate editing."""
from admittance import *
from random import Random
import time,shutil
from pathlib import Path
from preflight import verified
from engine import run as physics
from factor import integrity as validate_root
s.frozen_check=validate_root
from collections import Counter
folder=ROOT/'extra/xy_panel'
def design():
    old=ROOT/'extra/admittance_v2'
    assert read(old/'done.json')['winner']==4
    first=read(old/'receipts/xy04-push25-615-both-reverse-p6.json')['case']
    assert first['response']==[0.,.62,.85,.025]
    batches=[]
    for i in range(8):
        x=1001+i
        g=Random(171216000+x)
        u=lambda a,b:round(g.uniform(a,b),7)
        e=dict(slot=x,split='independent_push_development',blind_sensor_seed=17100000+x,
            onset=10*g.randint(85,258),ramp=10*g.randint(6,18),duration=10*g.randint(54,111),
            slow_fall=10*g.randint(45,85),torque_Nm=round([1.50,2.25,2.55,2.10,1.82,2.32,2.65,2.18][i]+u(-.04,.04),7),
            dx=u(-.014,.014),dy=u(-.014,.014),yaw_deg=u(-1.75,1.75),
            bias_N=u(-.12,.12),sigma_N=u(.03,.12),delay=i%4,mass_scale=u(.78,1.6),
            damping_Nms=u(.23,.56),finger_mu=u(.82,1.14),wheel_mu=u(.76,1.17),friction_Nm=u(.23,1.04))
        jobs=[]
        for profile in ('quiet','sustain','release','reverse'):
            for name,law in [('fixedgain0',[0.,0.,0.,.05]),('fixedgain4',first['response'])]:
                jobs.append(dict(first,group=name,response=law,env=e,profile=profile))
        g.shuffle(jobs)
        batches.append(jobs)
    return batches
def do(c):
    s.frozen_check()
    t=key(c)
    f=folder/'receipts'/(t+'.json')
    if not f.exists():
        v=physics(c)
        assert v['id']==t and v['steps']>0
        v.update(build=build,completed=s.now(),case=c)
        verified(folder,v)
        save(f,v)
    r=read(f)
    assert r['case']==c and r['build']==build
    verified(folder,r)
    assert sha((folder/'decisions'/(t+'.npz')).read_bytes())==r['decision_sha']
    print(s.now(),t,r['pass_strict'],r['failure'],r['peak_N'],flush=True)
    return r
def evaluate(rows):
    trials={};arms={}; summary={}
    for r in rows:
        trials.setdefault((r['env'],r['profile']),{})[r['group']]=r
        arms.setdefault((r['env'],r['group']),{})[r['profile']]=r
    for _,a in arms.items():
        for m in ('sustain','reverse'):
            assert a['release']['branch']==a[m]['branch']
    for k,v in trials.items():
        a,b=v['fixedgain0'],v['fixedgain4']
        assert a['case']['env']==b['case']['env'] and all(a[z]==b[z] for z in ['initial','opening','prefix'])
    for m in ('all','quiet','sustain','release','reverse'):
        cases=[v for (_,p),v in trials.items() if m=='all' or p==m]
        pairs=[(v['fixedgain0'],v['fixedgain4'])for v in cases]
        out=dict(n=len(pairs),same=sum(a['digest']==b['digest']for a,b in pairs))
        for field in ('full','continuous'):
            def ok(r):return r['pass_strict'] and (field=='full' or r['off_fingers']==0)
            out[field]=dict(old=sum(ok(a) for a,b in pairs),new=sum(ok(b) for a,b in pairs),
               gains=[a['id'] for a,b in pairs if ok(b) and not ok(a)],losses=[a['id']for a,b in pairs if ok(a)and not ok(b)])
        out['cases']=[dict(root=a['env'],profile=a['profile'],peak=[a['peak_N'],b['peak_N']],failure=[a['failure'],b['failure']],
            status=[a['pass_strict'],b['pass_strict']],first=b['surge']['first'],load_s=b['case']['env']['onset']*.002,off_s=b['off_tick']*.002,
            dropout=[a['off_fingers'],b['off_fingers']],offset=b['max_follow_xy_mm']) for a,b in pairs]
        summary[m]=out
    return dict(n=len(rows),summary=summary,steps=sum(r['steps']for r in rows))
if __name__=='__main__':
    with Path('independent_xy.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s.OUT=folder
        s.boot(YieldXY)
        for n in ('contacts','decisions','receipts','films','snapshots'):(folder/n).mkdir(parents=True,exist_ok=True)
        files=s.FULL+['src/compliant.py','src/surge.py','src/admittance.py','src/xy_panel.py']
        sources={n:sha(Path(n).read_bytes())for n in files}
        build=sha(s.json.dumps(sources,sort_keys=True).encode())
        jobs=design()
        registry=dict(jobs=jobs,sources=sources,build=build,controller=4)
        p=folder/'registry.json'
        if p.exists():assert read(p)==registry
        else:save(p,registry)
        print('locked',sha(p.read_bytes()),flush=True)
        out=[]
        with ProcessPoolExecutor(max_workers=3)as cohort:
            for i in range(0,8,2):
                while (ROOT/'HOLD').exists() or shutil.disk_usage(ROOT).free<60*2**30 or float(Path('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(12)
                out.extend(cohort.map(do,jobs[i]+jobs[i+1]))
                save(folder/('block%d.json'%i),evaluate(out))
        save(folder/'done.json',evaluate(out))
