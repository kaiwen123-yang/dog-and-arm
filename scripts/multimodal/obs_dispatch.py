"""Receipt-driven admission for the separate OBS runtime. Existing workers finish their own transactions."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import collections
import os
import subprocess
import sys
import time
from scripts.multimodal.obs_budget import REPO,guard,now,put,read,result_root
from scripts.multimodal.obs_eval import SEEDS

@dataclass
class Job:
    name:str
    mod:str
    args:list
    output:Path
    native:int=0
    gpu:int=0

def program(root,tag,mod,args,out,native=0,gpu=0):
    return Job(tag,'scripts.multimodal.'+mod,list(map(str,args))+['--root',str(root)],root/out,native,gpu)
def admission(root):
    a=read(root/'A/estimator-selection.json')
    if a is None:return
    scores=[]
    for p in sorted(root.glob('F/dev/O-ANA/*/r*/score.json')):
        d=read(p)
        if d['n']:scores.append((d['settle']/d['n'],len(d['cases']),str(p)))
    good=max(scores,default=(0,0,None))
    nav=a.get('navigation_evidence') or {}
    allow=bool(a['gate_passed'] and good[0]>=.9)
    pilot=bool(good[0]>=.9 and (allow or nav.get('supports_limited_pilot')))
    all_oracle=all((root/f'F/dev/O-ANA/{s}/r4/score.json').is_file() for s in SEEDS)
    # Record the bounded failure immediately when no calibrated visual route exists.
    if not (pilot or all_oracle or (not a['gate_passed'] and not nav.get('supports_limited_pilot'))):return
    dest=root/'F/visual-admission.json'
    selected=a.get('selected',{})
    spec=dict(admitted=allow,admit_pilot=pilot,seed=1701,max_dagger_round=4 if allow else (1 if pilot else 0),
           estimator_sha256=selected.get('sha256'),A_full_gate=a['gate_passed'],navigation_evidence=nav,
           Oracle_navigation_fraction=good[0],Oracle_denominator=good[1],Oracle_suite=good[2],
           reason='Actual native Oracle navigation and measured wrist coverage/calibration',excluded_results=None)
    old=read(dest)
    if old and old['admitted']:return
    if spec!=old:put(dest,spec)

def candidates(root):
    def J(tag,mod,args,out,n=0,g=0):return program(root,tag,mod,args,out,n,g)
    def exists(s):return (root/s).is_file()
    result=[]
    def add(*args):
        j=J(*args)
        if not j.output.is_file():result.append(j)
    scope='A/selection.json'
    add('look-select','obs_dynamic',['--stage','select','--workers',4],scope,4)
    if exists(scope):
        for k,out,workers in [('development','A/dev-members.json',3),('old','A/old-look-pairs.json',3),('full-development','A/dev-full.json',3)]:
            add('look-'+k,'obs_dynamic',['--stage',k,'--workers',workers],out,workers)
    add('teacher-prefix','obs_teacher',['--stage','prefix','--workers',6],'B/prefix.json',6)
    if exists(scope) and exists('B/prefix.json'):
        add('teacher-gate','obs_teacher',['--stage','gate','--workers',6],'B/gate.json',6)
    if exists('B/initial.json'):
        add('teacher-final-evidence','obs_teacher_evidence',['--final'],'B/evidence-closed.json')
    if exists('B/gate.json'):add('teacher-initial','obs_teacher',['--stage','initial','--workers',6],'B/initial.json',6)
    if exists('A/dev-full.json') and exists('A/dev-members.json') and exists('B/full/0031/result.json'):
        for size in (64,128):
            add(f'estimate-{size}','obs_estimator',['--stage','fit','--size',size],f'A/estimators/{size}/development.json',0,1)
        if all(exists(f'A/estimators/{s}/development.json') for s in (64,128)):
            if not exists('A/estimator-best.json'):add('est-select','obs_estimator',['--stage','select'],'A/estimator-best.json')
            else:
                more=read(root/'A/estimator-best.json')['needs_256']
                if more:add('estimate-256','obs_estimator',['--stage','fit','--size',256],'A/estimators/256/development.json',0,1)
                if more and exists('A/estimators/256/development.json'):
                    from scripts.multimodal.obs_estimator import choose
                    choose(root);more=read(root/'A/estimator-best.json')['needs_256']
                if not more and exists('A/old-look-pairs.json'):
                    add('vision-engineering','obs_vp6',[],'A/estimator-selection.json',2,1)
    if exists('F/first-success/source.json'):add('first-success','obs_followthrough',['first'],'F/first-success/checks.json',1)
    admission(root)
    visual=read(root/'F/visual-admission.json',{})
    for method in ['O-ANA','V-ANA']:
        if method=='V-ANA' and not visual.get('admit_pilot'):continue
        for s in SEEDS:
            if s!=1701 and not (exists(f'C/{method}/1701/r1/train.json') and exists(f'F/dev/{method}/1701/r1/score.json')):continue
            if method=='V-ANA' and not visual['admitted'] and s!=1701:continue
            limit=1 if method=='V-ANA' and not visual['admitted'] else 4
            for i in range(limit+1):
                before=f'C/{method}/{s}/r{i-1}';d=f'C/{method}/{s}/r{i}';dev=f'F/dev/{method}/{s}/r{i}'
                args=['--method',method,'--seed',s,'--round',i]
                if i and exists(before+'/train.json'):
                    add(f'dagger-{method}-{s}-{i}','obs_rollout',['dagger',*args,'--workers',4],d+'/dagger/complete.json',4)
                if (not i and len(list(root.glob('B/full/*/result.json')))>=8) or (i and exists(d+'/dagger/complete.json')):
                    add(f'learn-{method}-{s}-{i}','obs_learn',args,d+'/train.json',0,1)
                if exists(d+'/train.json'):
                    add(f'dev-{method}-{s}-{i}','obs_eval',['dev',*args,'--workers',4],dev+'/score.json',4)
    applicable=['O-ANA','V-ANA'] if visual.get('admitted') else ['O-ANA']
    if visual and all(exists(f'F/dev/{m}/{s}/r{i}/score.json') for m in applicable for s in SEEDS for i in range(5)) and (
        not visual['admit_pilot'] or visual['admitted'] or exists('F/dev/V-ANA/1701/r1/score.json')):
        add('freeze','obs_eval',['freeze'],'F/frozen.json')
    if exists('F/frozen.json'):
        packs=read(root/'F/frozen.json')['packages']
        for a in packs:
            m,s=a['method'],a['seed']
            for op,n in [('formal',5),('conditional',3)]:
                add(f'{op}-{m}-{s}','obs_eval',[op,'--method',m,'--seed',s,'--workers',n],f'F/{op}/{m}/{s}/summary.json',n)
        add('engineering-formal','obs_formal_teacher',['--workers',4],'F/formal/engineering/summary.json',4)
        if all(exists(f"F/{op}/{a['method']}/{a['seed']}/summary.json") for a in packs for op in ('formal','conditional')) and exists('F/formal/engineering/summary.json'):
            add('finish','obs_followthrough',['finish','--workers',4],'F/complete.json',4)
    if exists('B/gate.json') and not exists('B/initial.json') and read(root/'B/gate.json')['passed']:
        for batch in range(56):
            ids=range(504-8*batch,512-8*batch);receipt=f'B/borrowed/{batch:02d}.json'
            if exists(receipt) or all(exists(f'B/full/{i:04d}/result.json') for i in ids):continue
            add(f'teacher-borrow-{batch:02d}','obs_teacher_fill',['--batch',batch,'--workers',4],receipt,4)
            break
    return result

def pid_start(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
        return fields[19] if fields[0]!='Z' else None
    except FileNotFoundError:return None

def explicit_processes():
    jobs=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().decode().split('\0')
            if '-m' not in args or (p.parent/'cwd').resolve()!=REPO:continue
            idx=args.index('-m');mod=args[idx+1]
            if mod.startswith('scripts.multimodal.obs_'):jobs.append((mod,args[idx+2:],int(p.parent.name)))
        except (OSError,IndexError,UnicodeError):continue
    return jobs
def matches(j,args):
    def props(v):
        ans={};i=0
        while i<len(v):
            if v[i] and v[i]!='--workers':
                if v[i].startswith('--') and i+1<len(v):ans[v[i]]=v[i+1];i+=2;continue
                ans[v[i]]=True
            if v[i]=='--workers':i+=2
            else:i+=1
        return ans
    return props(j.args)==props(args)
def run(root):
    file=root/'F/queue.json';faults=root/'F/faults';faults.mkdir(exist_ok=True,parents=True)
    with (root/'F/scheduler.lock').open('a') as lock:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        version=Path(__file__).stat().st_mtime_ns
        active=read(file,{}).get('running',{});children={}
        while True:
            processes=explicit_processes()
            for key,v in list(active.items()):
                if pid_start(v['pid'])==v['start_ticks']:continue
                if key in children:children.pop(key).wait()
                if not Path(v['output']).is_file():
                    put(faults/(key+'.json'),dict(at=now(),job=v,reason='Worker exited without its final receipt',log=v['log']))
                del active[key]
            ready=candidates(root);waits=[]
            # Adopt isolated startup jobs before offering any additional native slots.
            for j in ready:
                if j.name in active:continue
                hit=next((pid for mod,args,pid in processes if j.mod==mod and matches(j,args)),None)
                if hit:
                    active[j.name]=dict(pid=hit,start_ticks=pid_start(hit),module=j.mod,args=j.args,native=j.native,gpu=j.gpu,
                         output=str(j.output),log='independent startup tmux window',adopted=True)
            for j in ready:
                if j.name in active or (faults/(j.name+'.json')).exists():continue
                if sum(x['native'] for x in active.values())+j.native>18 or sum(x['gpu'] for x in active.values())+j.gpu>2:
                    waits.append(j.name);continue
                if j.gpu:
                    free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                    if free<12288:waits.append(j.name);continue
                log=root/f'logs/{j.name}.log';log.parent.mkdir(exist_ok=True,parents=True)
                with log.open('ab') as stream:
                    proc=subprocess.Popen([sys.executable,'-u','-m',j.mod,*j.args],stdout=stream,stderr=subprocess.STDOUT,cwd=REPO,start_new_session=True)
                children[j.name]=proc;active[j.name]=dict(pid=proc.pid,start_ticks=pid_start(proc.pid),module=j.mod,args=j.args,
                        native=j.native,gpu=j.gpu,output=str(j.output),log=str(log),adopted=False)
            put(file,dict(at=now(),running=active,waiting=waits,faults=[p.name for p in faults.glob('*.json')],old_queue=read(root/'handoff/old_work_drained.json')['queue_observation'],deadline=None))
            if (root/'F/complete.json').exists() and not active:return
            if version!=Path(__file__).stat().st_mtime_ns:os.execv(sys.executable,[sys.executable,'-m','scripts.multimodal.obs_dispatch','--root',str(root)])
            time.sleep(3)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);x=p.parse_args();run(result_root(x.root))
