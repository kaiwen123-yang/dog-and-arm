"""One-shot discovery graph on D54. --plan is offline. --run executes simulation only."""
import argparse, fcntl, json, os, shutil, time, traceback, multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from hashlib import sha256
from .journal import update
from .matrix import grid,next_jobs,summary,Job
from .bridge import preflight,simulate,fit,NEW,PRIOR,BASE,digest,check

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid()))
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def validate(receipt,d):
    r=json.loads(receipt.read_text())
    job=Job(**r['spec'])
    check(job.key==d.name and r['experiment']=='MM10-probes',d.name)
    check(0<r['cost']['paid']<=job.bound,'invalid cost')
    expected={'deploy.pt','resume.pt'} if job.lane=='fit' else {'motion.npz'}
    if job.lane=='vision':expected.add('sensors.npz')
    check(expected<=set(r['outputs']),'incomplete outputs '+d.name)
    for name,h in r['outputs'].items():
        check(Path(name).name==name and digest(d/name)==h,d.name+' '+name)
    return r

def invoke(job):
    d=NEW/'jobs'/job.key
    d.mkdir(parents=True,exist_ok=True)
    from scripts.mm09.common import key
    with (d/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=d/'receipt.json'
        if receipt.exists():return validate(receipt,d)
        if (d/'fault.json').exists():return json.loads((d/'fault.json').read_text())
        cost={'paid':0,'secondary':0,'steps':0}
        spec=asdict(job)
        if (d/'started.json').exists():
            return dict(spec=spec,at=now(),error='previous worker exited without receipt, isolated',reserved=job.bound)
        save(d/'started.json',dict(start=now(),pid=os.getpid(),spec=spec,bound=job.bound))
        try:
            r=(fit if job.lane=='fit' else simulate)(job,d,cost)
            check(0<cost['paid']<=job.bound,'cost outside reservation')
            files={p.name:digest(p) for p in d.iterdir() if p.is_file() and p.suffix in ('.pt','.npz')}
            item=dict(r,spec=spec,at=now(),cost=cost,outputs=files,experiment='MM10-probes',key=key(spec))
            save(receipt,item)
            return json.loads(receipt.read_text())
        except Exception as exc:
            record=dict(error=type(exc).__name__+': '+str(exc)[:320],spec=spec,at=now(),reserved=job.bound,cost=cost)
            (d/'fault.log').write_text(traceback.format_exc())
            save(d/'fault.json',record)
            return record

def slots():
    cap=len(os.sched_getaffinity(0))
    p=Path('/sys/fs/cgroup/cpu.max')
    if p.exists():
        quota,interval=p.read_text().split()
        if quota!='max':cap=min(cap,max(1,int(quota)//int(interval)))
    return max(1,min(25,cap)-3)

def dispatchable(todo,running,n,gpus,memory,free,gpu_free):
    # n includes GPU trainers. Four camera workers maximum. Fit reservation includes context.
    counts=Counter(x.lane for x in running)
    active=len(running);out=[]
    for j in todo:
        if active>=n:break
        if j.lane=='vision' and counts['vision']>=4:continue
        if j.lane=='fit' and (counts['fit']>=gpus or gpu_free<7000):continue
        ask=4 if j.lane in ('fit','vision') else 2
        if memory<ask+8 or free<101:continue
        memory-=ask;free-=1
        if j.lane=='fit':gpu_free-=6000
        counts[j.lane]+=1;active+=1;out.append(j)
    return out

def resources():
    from scripts.mm08.runtime import memory,gpu
    m=memory();s=m['stat']
    # Reclaimable page cache alone must not make a 120 GiB machine appear full.
    clean=max(0,min(s['inactive_file'],s['file']-s['shmem'])-s['file_dirty']-s['file_writeback'])
    mem=(m['limit']-m['current']+clean*.75)/2**30 if m['full10']<2 else 0
    return round(mem,2),round(shutil.disk_usage(NEW).free/2**30,2),gpu()['free_MiB']

def run(args):
    from scripts.mm10.recheck import load
    NEW.mkdir(parents=True,exist_ok=True)
    with (NEW/'scheduler.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=load(BASE/'results/multimodal/mm09_20261210')
        del proof
        pin=preflight()
        pin['code']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
        if (NEW/'pin.json').exists():check(json.loads((NEW/'pin.json').read_text())==pin,'changed experiment code')
        save(NEW/'pin.json',pin)
        n=min(args.workers,slots())
        done={};failed={};busy={}
        for p in sorted((NEW/'jobs').glob('*/receipt.json')):
            done[p.parent.name]=validate(p,p.parent)
        for p in (NEW/'jobs').glob('*/fault.json'):
            check(p.parent.name not in done,'conflicting status '+p.parent.name)
            failed[p.parent.name]=json.loads(p.read_text())
        last_report=None
        ctx=multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=n,mp_context=ctx) as pool, ProcessPoolExecutor(max_workers=min(args.gpuslots,n),mp_context=ctx) as trainers:
            while True:
                graph={j.key:j for j in [*grid(),*next_jobs(done)]}
                seen=set(done)|set(failed)|{j.key for j in busy.values()}
                pending=[j for k,j in graph.items() if k not in seen]
                pending.sort(key=lambda j:(j.lane!='eval',j.i))
                stop=(NEW/'STOP').exists()
                caps=resources() if pending and not stop else None
                if caps:
                    for j in dispatchable(pending,busy.values(),n,args.gpuslots,*caps):
                        executor=trainers if j.lane=='fit' else pool
                        busy[executor.submit(invoke,j)]=j
                active=[j.key for j in busy.values()]
                state=('draining' if busy else 'stopped') if stop else (
                    'running' if busy else ('waiting_for_resources' if pending else ('incomplete' if failed else 'graph_exhausted')))
                latest=dict(at=now(),state=state,total=len(graph),complete=len(done),errors=failed,active=active,
                    ready=len(set(graph)-seen-set(active)),capacity_GiB_disk_GiB_GPU_MiB=caps,
                    actual_paid={unit:sum(r['cost']['paid'] for r in done.values() if (r['spec']['lane']=='fit')==flag)
                                 for unit,flag in [('optimizer',True),('native',False)]},
                    results=summary(done),official=False,physical_commands=0)
                save(NEW/'latest.json',latest)
                stamp=(latest['at'][:10],state,len(done),len(failed),len(graph))
                if stamp!=last_report:
                    try:
                        update(NEW,latest,done,failed)
                        last_report=stamp
                    except OSError:
                        traceback.print_exc()
                if not busy:
                    if stop or not pending:return int(bool(failed))
                    time.sleep(30);continue
                finished,_=wait(busy,timeout=10,return_when=FIRST_COMPLETED)
                for future in finished:
                    job=busy.pop(future);r=future.result()
                    if 'error' in r:
                        failed[job.key]=r
                        save(NEW/'jobs'/job.key/'fault.json',r)
                    else:done[job.key]=r
                    with (NEW/'events.jsonl').open('a') as f:
                        print(json.dumps([now(),job.key,r.get('error','done'),r.get('cost')]),file=f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--workers',type=int,default=22)
    p.add_argument('--gpuslots',type=int,default=3)
    a=p.parse_args()
    if not a.run or a.plan:
        jobs=list(grid());print(json.dumps(dict(initial=len(jobs),lanes=Counter(j.lane for j in jobs),
            root=str(NEW),native_upper_initial=sum(j.bound for j in jobs if j.lane!='fit'),
            updates=sum(j.bound for j in jobs if j.lane=='fit'),simulation_launched=False),indent=2));return
    if not 1<=a.gpuslots<=5 or not 1<=a.workers<=22 or not __debug__:p.error('resource or assertion settings')
    return run(a)
if __name__=='__main__':raise SystemExit(main())
