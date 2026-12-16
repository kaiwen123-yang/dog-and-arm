"""Resource checks, atomic receipts and restartable CPU-only execution for D54."""
from pathlib import Path
import os,sys,datetime,json,time,shutil,fcntl,hashlib,traceback
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from engine import run,job,key,ROOT,sha

C=Path('/sys/fs/cgroup')
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def load(path):return json.loads(Path(path).read_bytes())
def save(path,value):
    dest=Path(path)
    tmp=dest.with_suffix('.pending.'+str(os.getpid()))
    with tmp.open('w') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dest)

def check():
    if not __debug__ or Path.cwd()!=ROOT or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('isolated D54 root required')
    if os.sched_getscheduler(0)!=os.SCHED_IDLE or os.environ['OPENBLAS_NUM_THREADS']!='1':raise RuntimeError('idle/single thread required')

def stamp(files):
    sources={s:sha(Path(s).read_bytes()) for s in files}
    return sha(json.dumps(sources,sort_keys=True).encode()),sources

def usage():
    return int((C/'cpu.stat').read_text().split()[1])/1e6,time.monotonic()

def limit(prev):
    cur=usage()
    util=(cur[0]-prev[0])/max(.001,cur[1]-prev[1])
    quota,period=(C/'cpu.max').read_text().split()
    available=int(quota)/int(period)
    free=shutil.disk_usage(ROOT).free/2**30
    psi=[float((C/(n+'.pressure')).read_text().split()[1].split('=')[1]) for n in ('cpu','memory','io')]
    anon=int(dict(s.split() for s in (C/'memory.stat').read_text().splitlines())['anon'])/2**30
    cap=max(0,min(6,int(available-util-5)))
    if (ROOT/'HOLD').exists() or anon>89 or free<55 or psi[0]>2 or psi[1]>.5 or psi[2]>2:cap=0
    return cur,dict(cap=cap,used=round(util,2),anon=round(anon,2),free_GiB=round(free,2),pressure=psi)

def one(c,version):
    check()
    t=key(c)
    path=ROOT/'receipts'/(t+'.json')
    if path.exists():raise RuntimeError(t+' duplicate')
    with (ROOT/'receipts'/(t+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        row=run(c)
        row.update(build=version,case=c,completed=now())
        save(path,row)
    return row['pass_strict'],row['failure'],row['steps']

def runset(stage,jobs,files=()):
    check()
    sources=['parent/pilot.py','parent/feedback.py','parent/scenarios.py','sources.sha256',
             'src/engine.py','src/sense.py','src/experiment.py','src/pool54.py',*files]
    version,hashes=stamp(sources)
    assert len(set(map(key,jobs)))==len(jobs)>0
    plan=dict(stage=stage,build=version,sources=hashes,jobs=jobs)
    planfile=ROOT/'delivery'/(stage+'.plan.json')
    if planfile.exists() and load(planfile)!=plan:raise ValueError('frozen inputs changed '+stage)
    if not planfile.exists():save(planfile,plan)
    pending=[]
    for c in jobs:
        path=ROOT/'receipts'/(key(c)+'.json')
        if path.exists():
            r=load(path)
            if r['build']!=version or r['case']!=c or not (ROOT/'snapshots'/(key(c)+'.npz')).exists():
                raise ValueError('receipt/source mismatch: '+key(c))
        else:pending.append(c)
    prev=usage()
    active={}
    with ProcessPoolExecutor(max_workers=6) as pool:
        while pending or active:
            if active:
                finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for f in finished:
                    c=active.pop(f)
                    print(now(),key(c),*f.result(),flush=True)
            if time.monotonic()-prev[1]<.7:time.sleep(.8)
            prev,res=limit(prev)
            if stamp(sources)[0]!=version:raise RuntimeError('code changed mid-run')
            while pending and len(active)<res['cap']:
                c=pending.pop(0)
                active[pool.submit(one,c,version)]=c
            save(ROOT/'status.json',dict(at=now(),stage=stage,active=list(map(key,active.values())),
                complete=len(jobs)-len(pending)-len(active),pending=len(pending),total=len(jobs),resource=res))
    rows=[load(ROOT/'receipts'/(key(c)+'.json')) for c in jobs]
    save(ROOT/'delivery'/(stage+'.json'),dict(stage=stage,build=version,rows=rows,at=now()))
    return rows

def restrict():
    check()
    lock=(ROOT/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock

if __name__=='__main__':
    with restrict():
        # Check legacy replay at the actual production interface before collecting new labels.
        old={r['name']:r for r in load(ROOT/'parent/trials.json')}
        fixtures=[job(i,t,l,group='legacy') for i,t,l in
            [(0,'assist','arm'),(4,'quiet','p6'),(6,'release','both'),(5,'resist','body')]]
        for r in runset('legacy',fixtures):
            assert all(r[k]==old[r['name']][k] for k in ('digest','pass_p6','steps','peak_N','tcp_mm','door_deg'))
        save(ROOT/'delivery/legacy.gate.json',dict(equivalent=True,count=4,time=now()))
        runset('fitdata',[job(i,p,'p6',group='fitdata') for i in range(20,28)
                         for p in ('quiet','release','assist')])
        save(ROOT/'fitdata.done.json',dict(time=now(),count=24))

