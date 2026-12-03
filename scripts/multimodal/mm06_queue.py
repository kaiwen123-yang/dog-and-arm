"""Durable MM06 readiness dispatcher. No elapsed-time stop or quota reset."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import asdict, dataclass

from scripts.multimodal.mm05_common import SEEDS, REPO, read, write
from scripts.multimodal.mm06_caps import funded_last_block
from scripts.multimodal.mm06_account import R, F, get, now, gpu

METHODS=('M06-BC','M06-RL','M06-CUR')
QUANTUM=8192
RECEIPTS=F/'jobs'

@dataclass
class Job:
    key:str
    command:list
    output:str
    native:int=0
    heavy:int=0
    width:int=1

def job(key,module,args,output,native=0,heavy=0,width=1):
    return Job(key,[sys.executable,'-u','-m','scripts.multimodal.'+module,*map(str,args)],str(output),native,heavy,width)

def execute(j):
    config=get(F/'cpu-pool.json')
    if config and j.key not in ('teacher','interface'):
        os.sched_setaffinity(0,set(config['learner_coordinator_io_cpus']))
    base=RECEIPTS/j.key
    base.mkdir(parents=True,exist_ok=True)
    with (base/'lease.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if (base/'done.json').exists():return
        if not Path(j.output).exists():
            env=os.environ.copy()
            env['MM06_AUX_WIDTH']=str(j.width)
            write(base/'started.json',dict(at=now(),pid=os.getpid(),job=asdict(j)))
            with (R/f'logs/{j.key}.log').open('ab',buffering=0) as log:
                p=subprocess.Popen(j.command,env=env,stdout=log,stderr=subprocess.STDOUT)
                code=p.wait()
            if code or not Path(j.output).is_file():
                write(F/f'faults/{j.key}.json',dict(at=now(),returncode=code,expected=j.output,log=str(R/f'logs/{j.key}.log'),
                      recovery='Reconcile the paid ledger and exact checkpoint before retrying this job.'))
                return
        write(base/'done.json',dict(at=now(),output=j.output))

def main_dir(m,s,b):return R/f'D/main/{m}/{s}/block{b}'
def suite(role,m,s,b):return F/f'eval/{role}/{m}/{s}/block{b}/cases.json'
def all_suites(block):
    return all(suite('dev',m,s,block).exists() for m in METHODS for s in SEEDS)
def extension():
    a=get(R/'E/admission.json')
    c=get(F/'continuation.json')
    if a is None or c is None:return None
    active=list(c['extend'])
    if a['admitted']:
        active=['M06-CUR','M06-CUR-WM']+[m for m in active if m!='M06-CUR']
    return active

def auxiliary():
    # Exact finite scientific prerequisites. Independent seeds share free resources.
    if (F/'first-success/source.json').exists():
        yield job('first-success','mm06_eval',['first'],F/'first-success/checks.json',1,0,1)
    if not (R/'D/teacher/ready.json').exists():
        yield job('teacher','mm06_observe_collect',[],R/'D/teacher/ready.json',6)
    if not (R/'C/reward-v2.json').exists():
        yield job('reward','mm06_main',['reward'],R/'C/reward-v2.json')
    yield from prep()
    for s in SEEDS:
        for m in (*METHODS,'M06-CUR-WM'):
            for b in (1,2,3,4):
                path=main_dir(m,s,b)
                if (path/'complete.json').exists():
                    yield job(f'dev-{m}-{s}-{b}','mm06_eval',['dev','--seed',s,'--method',m,'--block',b,'--policy',path/'deploy.pt'],suite('dev',m,s,b),1)
        if (main_dir('M06-CUR',s,2)/'complete.json').exists():
            yield job(f'world-{s}','mm06_world',['seed','--seed',s],R/f'E/{s}/screen.json',1,1)
        if all((main_dir(m,s,2)/'complete.json').exists() for m in METHODS):
            d=R/f'C/IQL/{s}'
            yield job(f'iql-{s}','mm06_main',['iql','--seed',s],d/'complete.json',0,1)
            if (d/'complete.json').exists():
                yield job(f'iql-dev-{s}','mm06_eval',['iql','--seed',s,'--policy',d/'deploy.pt'],suite('iql','M06-IQL',s,1),1)
    if all_suites(2) and all_suites(1):
        yield job('decision','mm06_eval',['decision'],F/'continuation.json',1)
    if all((R/f'E/{s}/screen.json').exists() for s in SEEDS):
        yield job('world-admission','mm06_world',['admission'],R/'E/admission.json')
    ext=extension()
    if ext is not None and all(suite('dev',m,s,b).exists() for m in ext for s in SEEDS for b in range(3,funded_last_block(ext)+1)):
        yield job('final-physics','mm06_eval',['final'],F/'formal.json',12,0,12)

def prep():
    # A/B collection and interface validation have their own atomic receipts.
    spec=get(F/'preparation-jobs.json',[])
    for item in spec:
        if all((R/k).is_file() for k in item['requires']):
            yield job(item['key'],item['module'],item['args'],R/item['output'],item['native'],item['heavy'],item.get('width',1))

def requires_reservation(seed):
    reserve=F/f'paid-reservations/{seed}-CUR.json'
    auth=get(F/f'authorizations/{seed}-CUR-replacement.json',{})
    return reserve.is_file() and not (auth.get('approved') is True and auth.get('decisions')==256 and auth.get('source'))

def quantum_group(inflight):
    main_active=[j for j in inflight.values() if j.key.startswith('train-')]
    candidates=[]
    extensions=extension()
    for s in SEEDS:
        if not (R/f'H06-common/{s}/best.json').exists() or not (R/'C/reward-v2.json').exists():continue
        for b in (1,2,3,4):
            if b>2 and extensions is not None and b>funded_last_block(extensions):break
            methods=list(METHODS if b<=2 else (extensions or []))
            if b<=2 and requires_reservation(s) and (main_dir('M06-CUR',s,1)/'paid-hold.json').exists():
                methods=[m for m in methods if m!='M06-CUR']
            if not methods:break
            if all((main_dir(m,s,b)/'complete.json').exists() for m in methods):continue
            if b==2 and any(not (main_dir(m,s,1)/'complete.json').exists() for m in methods):break
            if b>1 and 'M06-CUR' in methods and not (main_dir('M06-CUR',s,b-1)/'student-prefixes.json').exists():break
            if b>2 and 'M06-BC' in (extensions or []) and not (main_dir('M06-BC',s,b-1)/'complete.json').exists():break
            counts={}
            for m in methods:
                d=main_dir(m,s,b)
                done=64 if (d/'complete.json').exists() else 0
                if done!=64:
                    for q in range(1,65):
                        if not (d/f'quantum-{q:02d}.json').exists():break
                        done=q
                counts[m]=done
            q=min(counts.values())+1
            if q>64:
                raise RuntimeError(f'Missing complete block receipt after the last quantum {s}/{b}')
            missing=[m for m in methods if counts[m]<q]
            holds=get(F/'method-holds.json',{})
            runnable=[m for m in missing if m not in holds and not (F/f'faults/train-{m}-{s}-b{b}-q{q:02d}.json').exists()]
            if not runnable:break
            missing=runnable
            candidates.append((b,q,s,missing))
            break
    if not candidates:return []
    if main_active:
        matches=[c for c in candidates if any(f'-{c[2]}-b{c[0]}-' in j.key for j in main_active)]
        if not matches:return []
        b,q,s,methods=min(matches)
        if any(not j.key.endswith(f'q{q:02d}') for j in main_active):return []
    else:
        previous=get(F/'cohort.json',{}).get('seed',SEEDS[-1])
        b,q,s,methods=min(candidates,key=lambda c:(c[0],c[1],(SEEDS.index(c[2])-SEEDS.index(previous)-1)%len(SEEDS)))
    result=[]
    for m in methods:
        prefix=f'train-{m}-{s}-b{b}-q{q:02d}'
        # With an active native auxiliary keep its slots. Use the sixth lane when available.
        aux_native=sum(j.native for j in inflight.values() if not j.key.startswith('train-'))
        width=5 if aux_native or q==1 else 6
        end=main_dir(m,s,b)/('complete.json' if q==64 else f'quantum-{q:02d}.json')
        if m=='M06-CUR' and b==1 and q==64 and requires_reservation(s):
            prefix+='-hold';end=main_dir(m,s,b)/'paid-hold.json'
        result.append(job(prefix,'mm06_fast_worker',['quantum','--seed',s,'--method',m,'--block',b,'--worlds',width,'--target',q*QUANTUM],end,width,1))
    return result

def process_alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except FileNotFoundError:return False

def dispatcher():
    F.mkdir(parents=True,exist_ok=True)
    with (F/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        version=Path(__file__).stat().st_mtime_ns
        active={}
        for key,spec in get(F/'queue.json',{}).get('running',{}).items():
            if process_alive(spec['pid']):
                args=Path(f"/proc/{spec['pid']}/cmdline").read_bytes().split(b'\x00')
                if os.fsencode(RECEIPTS/key/'command.json') in args:active[key]=(spec['pid'],Job(**spec['job']))
        pending={}
        children={}
        while True:
            for k in list(active):
                proc=children.get(k)
                ended=proc.poll() is not None if proc else not process_alive(active[k][0])
                if ended and proc is None:
                    try:os.waitpid(active[k][0],os.WNOHANG)
                    except ChildProcessError:pass
                if ended:
                    if not (RECEIPTS/k/'done.json').exists() and not (F/f'faults/{k}.json').exists():
                        write(F/f'faults/{k}.json',{'at':now(),'reason':'worker exited without an atomic receipt','log':str(R/f'logs/{k}.log')})
                    active.pop(k)
                    children.pop(k,None)
            jobs={k:v[1] for k,v in active.items()}
            candidates=list(auxiliary())
            quanta=quantum_group(jobs)
            # Reserve up to three free native slots and one optimizer for a ready
            # auxiliary. Restrict main to the selected seed during a mixed quantum.
            auxiliaries=[j for j in candidates if j.key!='first-success']
            reserve=[];native_used=sum(x.native for x in jobs.values() if not x.key.startswith('train-'))
            heavy_used=sum(x.heavy for x in jobs.values() if not x.key.startswith('train-'))
            if quanta:
                for j in auxiliaries:
                    if j.key.startswith('prefix-'):continue
                    if j.key in jobs or Path(j.output).is_file() or (F/f'faults/{j.key}.json').exists():continue
                    if native_used+j.native<=3 and heavy_used+j.heavy<=1:
                        reserve.append(j);native_used+=j.native;heavy_used+=j.heavy
                if native_used:
                    for j in quanta:
                        j.native=5;j.command[j.command.index('--worlds')+1]='5'
            candidates=[j for j in candidates if j.key=='first-success']+reserve+quanta+[j for j in auxiliaries if j not in reserve]
            waits={}
            for j in candidates:
                if Path(j.output).is_file() or j.key in jobs or (RECEIPTS/j.key/'done.json').exists():continue
                if (F/f'faults/{j.key}.json').exists():
                    waits[j.key]='fault';continue
                if j.key=='teacher' and subprocess.run(['pgrep','-f','^.*python .*scripts[.]multimodal[.]mm06_observe_collect$'],stdout=subprocess.DEVNULL).returncode==0:
                    waits[j.key]='native teacher already active';continue
                hold=F/'method-holds.json'
                if j.key.startswith('train-') and j.command[j.command.index('--method')+1] in get(hold,{}):
                    waits[j.key]='native code repair in progress';continue
                reason=None
                if j.key.startswith('prefix-') and sum(k.startswith('prefix-') for k in jobs)>=2:reason='two auxiliary prefix slots'
                if sum(x.native for x in jobs.values())+j.native>18:reason='native pool'
                if sum(x.heavy for x in jobs.values())+j.heavy>3:reason='GPU optimizer slots'
                if j.heavy and reason is None and gpu()['free_MiB']<12288:reason='transient GPU reserve'
                if reason:
                    waits[j.key]=reason
                    pending.setdefault(j.key,time.monotonic())
                    continue
                base=RECEIPTS/j.key
                base.mkdir(parents=True,exist_ok=True)
                write(base/'command.json',asdict(j))
                write(base/'admit.json',dict(at=now(),ready_wait_s=max(0.,time.monotonic()-pending.pop(j.key,time.monotonic()))))
                p=subprocess.Popen([sys.executable,'-m','scripts.multimodal.mm06_queue','worker',str(base/'command.json')])
                if j.key.startswith('train-'):
                    seed=int(j.command[j.command.index('--seed')+1])
                    write(F/'cohort.json',dict(seed=seed,at=now(),job=j.key))
                children[j.key]=p; active[j.key]=(p.pid,j); jobs[j.key]=j
            write(F/'queue.json',dict(at=now(),pid=os.getpid(),running={k:dict(pid=v[0],job=asdict(v[1])) for k,v in active.items()},
                queued=waits,paid_reservations={str(s):get(F/f'paid-reservations/{s}-CUR.json') for s in SEEDS if requires_reservation(s)},
                ready_wait_s={k:time.monotonic()-v for k,v in pending.items()},max_native=18,max_heavy_gpu=3,wall_clock_stop=False))
            if (F/'formal.json').exists() and all(suite('iql','M06-IQL',s,1).exists() for s in SEEDS) and all((R/f'A/fixed-histories/{s}.json').exists() for s in SEEDS) and not active:
                write(F/'workflow-complete.json',dict(at=now(),formal=str(F/'formal.json'),allocation='receipt-driven'))
                return
            if Path(__file__).stat().st_mtime_ns != version:
                os.execv(sys.executable,[sys.executable,'-m','scripts.multimodal.mm06_queue'])
            time.sleep(2)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':execute(Job(**read(sys.argv[2])))
    else:dispatcher()
