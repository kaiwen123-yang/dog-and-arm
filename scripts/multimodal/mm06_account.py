"""Live receipt accounting. Only committed boundaries contribute main student decisions."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo

from scripts.multimodal.mm05_common import read, write

R = Path('/root/autodl-tmp/mm06-20261203')
F = R/'F'
def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def get(path, default=None):
    try:
        return read(path)
    except FileNotFoundError:
        return default

def accounting():
    teachers=list((R/'D/teacher').glob('*/reservation.json'))
    teacher_steps=0
    finished=0
    teacher_success=0
    for p in teachers:
        record=get(p.parent/'result.json')
        if record:
            finished+=1
            teacher_success+=int(record['success'])
            teacher_steps+=record['paid_substeps']
        else:
            teacher_steps+=(get(p.parent/'progress.json',{}) or {}).get('substeps',0)
    chains={}; decisions=0;total_physics=0
    for p in sorted((R/'D/main').glob('*/*/block*/progress.json')):
        d=read(p)
        paid=d.get('paid',{})
        n=d.get('decisions',paid.get('students',paid.get('decisions',d.get('students'))))
        if n is None:
            raise KeyError('Unknown main payment schema: '+str(p))
        sub=d.get('substeps',paid.get('substeps',0))
        chains[str(p.parent.relative_to(R))]={'students':n,'substeps':sub,'updates':d.get('updates'),'frame0':d.get('frame0',paid.get('frame0'))}
        decisions+=n
        total_physics+=sub
    bc={}
    for seed in [1701,1702,1703]:
        base=R/f'H06-common/{seed}'
        state=get(base/'progress.json',{})
        bc[str(seed)]={'updates':state.get('updates',state.get('update',state.get('step'))),'best':(base/'best.json').exists()}
    public=get(F/'formal.json',{})
    return dict(at=now(),teacher_attempts=len(teachers),teacher_finished=finished,teacher_success=teacher_success,
                teacher_actual_substeps_lower_bound=teacher_steps,common_BC=bc,main_retained_decisions=decisions,
                main_retained_substeps=total_physics,main_chains=chains,public_cases=public.get('public_denominator'),
                public_success=public.get('public_success'),heldout=public.get('heldout_denominator'),
                outstanding_faults=[p.stem for p in (F/'faults').glob('*.json')],
                payment_note='Committed main receipts. In-flight or interrupted work is accounted separately by its owner; absence of a receipt is not a zero cost.')
def gpu():
    names=['utilization.gpu','memory.used','memory.free','power.draw']
    o=subprocess.check_output(['nvidia-smi','--query-gpu='+','.join(names),'--format=csv,noheader,nounits'],text=True).splitlines()[0]
    return dict(zip(['busy_pct','used_MiB','free_MiB','power_W'],map(float,o.split(','))))
def sample(prev=None):
    cgroup=Path('/sys/fs/cgroup')
    usage=int(dict(line.split() for line in (cgroup/'cpu.stat').read_text().splitlines())['usage_usec'])
    t=time.monotonic()
    ledger=accounting()
    info={'at':now(),'monotonic_s':t,'cpu_usec':usage,'ram_bytes':int((cgroup/'memory.current').read_text()),
          'ram_limit':int((cgroup/'memory.max').read_text()),'cpu_max':(cgroup/'cpu.max').read_text().strip(),
          'disk_free_GiB':round(shutil.disk_usage(R).free/(1024**3),1),'gpu':gpu(),
          'main_retained_decisions':ledger['main_retained_decisions'],'teacher_finished':ledger['teacher_finished'],
          'jobs':list(get(F/'queue.json',{}).get('running',{}))}
    if prev and t>prev['monotonic_s']:
        dt=t-prev['monotonic_s']
        info.update(interval_s=dt,busy_cpu_cores=(usage-prev['cpu_usec'])/1e6/dt,
                    student_decisions_per_s=(info['main_retained_decisions']-prev['main_retained_decisions'])/dt)
    write(F/'resource.json',info)
    write(F/'budget-live.json',ledger)
    with (F/'resources.jsonl').open('a') as out:out.write(json.dumps(info)+'\n')
    return info
def show():
    a=accounting()
    print('D54  MM06   '+a['at'])
    print(f"Teacher {a['teacher_finished']}/48   Common BC "+' / '.join(str(v['updates'] or 0) for v in a['common_BC'].values()))
    print(f"Retained students {a['main_retained_decisions']:,}   Native student substeps {a['main_retained_substeps']:,}")
    print("Method          Seed   Block   Decisions   Frame0   Warm Q   Main Q   Joint actor")
    for key,v in a['main_chains'].items():
        _,_,m,seed,b=key.split('/')
        u=v['updates'] or {}
        print(f"{m:<14} {seed}   {b[-1]:>3}  {v['students']:>10,} {v['frame0']:>8,} {u.get('warm_Q',0):>8,} {u.get('Q',0):>8,} {u.get('joint_actor',0):>10,}")
    q=get(F/'queue.json',{});g=get(F/'resource.json',{})
    print('Running: '+', '.join(q.get('running',{})))
    print(f"GPU busy {g.get('gpu',{}).get('busy_pct')}%   GPU used {g.get('gpu',{}).get('used_MiB')} MiB   Free disk {g.get('disk_free_GiB')} GiB")
    print('Open faults: '+(', '.join(a['outstanding_faults']) or '0'))
    pub=get(F/'published.json',{})
    print('GitHub main: '+str(pub.get('commit','pending'))[:12]+'  '+str(pub.get('at','')))
    print('Full ledger and queue: '+str(F))
if __name__=='__main__':
    import sys
    if 'screen' in sys.argv or 'show' in sys.argv:
        while True:
            if 'screen' in sys.argv:print(chr(27)+'[2J'+chr(27)+'[H',end='')
            show()
            if 'screen' not in sys.argv or (F/'published-final.json').exists():break
            time.sleep(10)
    elif 'watch' in sys.argv:
        previous=None
        while not (F/'workflow-complete.json').is_file():
            previous=sample(previous)
            time.sleep(15)
    else:
        print(json.dumps(accounting(),indent=2,ensure_ascii=False))
