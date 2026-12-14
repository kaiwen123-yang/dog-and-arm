"""Dedicated CPU-only D54 queue. No training, SSH, publishing or hardware endpoints.
Use an isolated root with src/, shadow/ (pinned P6), check/, rows/, logs/, tmp/.
Linux only. The operator starts a new tmux session using launch.sh.
"""
import os,time,sys,json,hashlib,fcntl,datetime,contextlib,io
from pathlib import Path
import tempfile
import shutil
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pilot import nominal,configure,run_one,stamp,identity
from scenarios import cases
from isolate import isolates
from review import main as review,source_key

R=Path(__file__).resolve().parent.parent
SOURCE=R/'shadow'
C=Path('/sys/fs/cgroup')


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def save(path,d):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(d,f,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(p):
    return json.loads(p.read_bytes())


def cpu():
    return int((C/'cpu.stat').read_text().split()[1])/1e6


def pressure(k):
    return float((C/(k+'.pressure')).read_text().split()[1].split('=')[1])


def cap(prev):
    u,t=prev;new=(cpu(),time.monotonic())
    cores=(new[0]-u)/max(.001,new[1]-t)
    q,period=(C/'cpu.max').read_text().split()
    quota=int(q)/int(period)
    anon=int(dict(s.split()for s in (C/'memory.stat').read_text().splitlines())['anon'])/2**30
    free=shutil.disk_usage(R).free/2**30
    psi=[pressure(k) for k in ('cpu','memory','io')]
    # Cgroup use includes this queue. Keep at least six cores beyond that estimate.
    limit=min(5,max(0,int(quota-cores-6)))
    if (R/'HOLD').exists() or anon>94 or free<40 or psi[0]>2.0 or psi[1]>.5 or psi[2]>2.0:
        limit=0
    return new,dict(cpu=round(cores,2),quota=quota,max_workers=limit,anon=round(anon,2),
                    free_gib=round(free,2),psi10=psi)


def check_worker():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!="" or os.sched_getscheduler(0)!=os.SCHED_IDLE:
        raise RuntimeError("Require CPU idle class and GPU disabled")
    if not __debug__ or os.environ.get("OMP_NUM_THREADS")!="1":
        raise RuntimeError("Assertions and one thread required")


def one(job):
    check_worker()
    return run_one(job)


def run_stage(name,jobs,limit=5):
    pending=[]
    for root,d,case in jobs:
        key=identity(case)
        f=d/(key+'.json')
        if f.is_file():
            r=load(f)
            assert r['name']==key and r['code']==stamp()
            continue
        if (d/(key+'.pending')).exists():
            raise RuntimeError("inspect incomplete receipt "+key)
        pending.append((root,d,case))
    active={}
    prev=(cpu(),time.monotonic())
    with ProcessPoolExecutor(max_workers=limit)as pool:
        while pending or active:
            if active:
                finished,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                for j in finished:
                    item=active.pop(j)
                    reply=j.result()
                    print(now(),name,*reply,flush=True)
            else:time.sleep(2)
            if time.monotonic()-prev[1]<.5:
                time.sleep(.5)
            prev,resource=cap(prev)
            while pending and len(active)<min(limit,resource['max_workers']):
                j=pending.pop(0)
                active[pool.submit(one,j)]=identity(j[-1])
            save(R/'status.json',dict(at=now(),stage=name,pending=len(pending),
                 active=list(active.values()),resource=resource,completed=len(jobs)-len(pending)-len(active)))


def main():
    check_worker()
    assert stamp()==source_key()
    assert R.resolve()==Path.cwd()
    primary=[(SOURCE,R/'rows',item)for item in cases()]
    controls=[(SOURCE,R/'check',item)for item in [nominal(),*isolates()]]
    assert len({identity(j[2])for j in primary+controls})==138
    if (R/'complete.json').exists():
        raise RuntimeError("Already finished")
    for directory in ('check','rows','tmp','logs'):
        (R/directory).mkdir(exist_ok=True)
    if not (R/'baseline.json').exists():
        prev=cpu(),time.monotonic()
        while True:
            time.sleep(2)
            prev,r=cap(prev)
            if r['max_workers']:break
        mod=configure(SOURCE)
        with tempfile.TemporaryDirectory(dir=R/'tmp')as t,contextlib.redirect_stdout(io.StringIO()):
            mod.run(mod.settings('push',1),Path(t),False,False,False)
            orig=load(Path(t)/'summary.json')
        save(R/'baseline.json',orig)
    run_stage('nominal',controls[:1],1)
    orig=load(R/'baseline.json');ref=load(R/'check/99-quiet-p6.json')
    assert orig["task_success"] and ref["pass_p6"]
    assert ref['door_deg']==orig['final_deg'] and ref['peak_N']==orig['max_door_force_N']
    assert ref['steps']==orig['physics_steps'] and ref['tcp_mm']==orig['max_grip_error_m']*1000
    save(R/'gate.json',dict(source=stamp(),equal=True,nominal=ref["door_deg"],at=now()))
    print(now(),'nominal qualified',ref["door_deg"],flush=True)
    run_stage('isolated',controls[1:])
    run_stage('paired',primary)
    rows=[load(R/'rows'/(identity(j[2])+'.json')) for j in primary]
    result=review(rows)
    if result['source']!=stamp():raise RuntimeError('source changed')
    checks=[load(R/'check'/(identity(j[2])+'.json')) for j in controls]
    save(R/'trials.json',rows);save(R/'controls.json',checks);save(R/'summary.json',result)
    save(R/'complete.json',dict(at=now(),source=stamp(),receipts=len(rows)+len(checks),
        p6_plain_steps=orig['physics_steps'],control_steps=sum(z['steps']for z in checks),
        panel_steps=result['all']['steps'],trained_steps=0,state='drained'))
    print(now(),'drained',result['all'],flush=True)


if __name__=="__main__":
    with (R/'writer.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

