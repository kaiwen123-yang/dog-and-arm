"""Admission and durable case accounting for the MM06 observability experiment on D54."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
import time

REPO = Path(__file__).resolve().parents[2]
REG = REPO/'results/planning/multimodal_mm06_observability_20261203/registration.json'
OLD = Path('/root/autodl-tmp/mm06-20261203')

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default

def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+f'.{os.getpid()}.part')
    with tmp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def result_root(root):
    path=Path(root).resolve()
    if path != Path('/root/autodl-tmp/mm06-obs-20261203'):
        raise ValueError(f'Unregistered MM06-OBS output {path}')
    return path

@contextmanager
def guard(path):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield

@contextmanager
def native_slot(root):
    pool=result_root(root)/'resources/native'
    pool.mkdir(exist_ok=True,parents=True)
    stream=None
    while stream is None:
        q=read(OLD/'F/queue.json',{})
        old=sum(v['job']['native'] for v in q.get('running',{}).values())
        for i in range(max(0,18-old)):
            handle=(pool/f'{i:02}.lock').open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close();continue
            stream=handle;stream.seek(0);stream.truncate()
            stream.write(str(os.getpid()));stream.flush()
            break
        if stream is None:time.sleep(.25)
    try:yield
    finally:stream.close()

def directory(root,category,case_id):
    return result_root(root)/'budget'/category/hashlib.sha256(str(case_id).encode()).hexdigest()

def attempt(root,category,case_id,maximum_steps):
    b=read(REG)['budgets']
    caps={'prefix':b['prefix']['attempts_cap'],'teacher':b['teacher']['full_attempts_cap'],
          'dagger':2*3*b['main_supervision']['DAgger_rounds_cap']*b['DAgger_collection']['per_method_seed_round_episode_attempts_cap'],
          'development':b['development']['full_attempts_total_cap'],'conditional':b['conditional_grasp']['suffix_attempts_total_cap'],
          'frozen':b['frozen_evaluation']['total_attempts_cap']-b['frozen_evaluation']['reload_and_first_success_attempts_cap'],
          'reload':b['frozen_evaluation']['reload_and_first_success_attempts_cap']}
    if category not in caps or maximum_steps<=0:raise ValueError((category,maximum_steps))
    if maximum_steps>(b['prefix']['substeps_per_attempt_cap'] if category=='prefix' else 100000):
        raise ValueError('Per-attempt physical budget exceeds registration')
    d=directory(root,category,case_id)
    with guard(d.parent/'.admission.lock'):
        if (d/'started.json').exists():
            raise RuntimeError(f'Reserved physical attempt {case_id}; inspect the existing state before resume')
        used=sum(1 for _ in d.parent.glob('*/started.json'))
        if used>=caps[category]:raise ValueError('No remaining '+category+' attempt budget')
        rec=dict(case_id=str(case_id),category=category,ordinal=used+1,started=now(),maximum_steps=int(maximum_steps),pid=os.getpid())
        put(d/'started.json',rec)
    return rec

def settle(root,category,case_id,steps,decisions=0,**extra):
    d=directory(root,category,case_id)
    with guard(d/'settle.lock'):
        reserved=read(d/'started.json')
        if not reserved or not 0<=int(steps)<=reserved['maximum_steps'] or not 0<=int(decisions)<=int(steps):
            raise ValueError((case_id,steps,decisions))
        p=d/'retained.json'
        rec=dict(case_id=str(case_id),category=category,steps=int(steps),decisions=int(decisions),**extra)
        old=read(p)
        if old:
            if any(old.get(k)!=v for k,v in rec.items()):raise RuntimeError('Concurrent incompatible case receipt')
            return old
        rec['settled']=now();put(p,rec)
    return rec
