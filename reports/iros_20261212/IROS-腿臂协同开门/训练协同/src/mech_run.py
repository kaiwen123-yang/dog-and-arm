"""F1, CPU only. One writer, finite batch permission and durable non-repeat issuance."""
import argparse
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path
from mech_plan import SRC, OUT, PIN, check, design, sha

def execute(job,digest):
    from mech_native import rt,run_case
    key = job['job']
    folder = OUT/'results'/key
    rt.write(folder/'worker.json',dict(pid=os.getpid(),at=rt.now(),plan=digest))
    try:
        plan = rt.read(OUT/'plan.json')
        check(rt.sha(OUT/'plan.json')==digest and job in plan['jobs'],'wrong job')
        record = run_case(job,plan,folder)
        record.update(at=rt.now(),pid=os.getpid(),plan=digest)
        rt.write(folder/'result.json',record)
        return record
    except BaseException:
        rt.write(folder/'error.json',dict(at=rt.now(),error=traceback.format_exc()))
        raise

def verify(rows):
    starts,prefixes = {},{}
    for r in rows:
        check(r['steps']>0 and r['steps']<=10*r['decisions'] and r['privileged'] and not r['onboard'],'invalid result')
        check(r['full']==(r['events']==12 and r['first_failure'] is None),'E12')
        check(r['init_sha']==starts.setdefault(r['root'],r['init_sha']),'root mismatch')
        pair = (r['root'],r['load'],tuple(r['pose']))
        check(r['prefix']==prefixes.setdefault(pair,r['prefix']),'FX/RZ pre-arm divergence')

def dispatch(plan,width,batches):
    from mech_native import rt
    digest = sha(OUT/'plan.json')
    todo = [j for j in plan['jobs'] if j['batch']<batches]
    done,active = {},{}
    def refresh(label,**extra):
        rows = list(done.values())
        status = dict(at=rt.now(),pid=os.getpid(),state=label,plan=digest,authorized_batches=batches,
                      privileged=True,onboard=False,workers=width,active=list(active.values()),planned=len(todo),
                      done=len(done),denominator=len(done),full=sum(r['full'] for r in rows),
                      frames=0,steps=sum(r['steps'] for r in rows),decisions=sum(r['decisions'] for r in rows),
                      triggered=sum(r['arm_tick'] is not None for r in rows),**extra)
        rt.write(OUT/'state.json',status)
        print(json.dumps(status),flush=True)
    def reconcile():
        for job in todo:
            key = job['job']
            folder = OUT/'results'/key
            if (folder/'result.json').exists():
                r = rt.read(folder/'result.json')
                check(rt.read(folder/'issued.json')['plan']==digest==r['plan'] and r['job']==key,'receipt identity')
                check(r['trace']==rt.sha(folder/'trace.npz'),'trace identity')
                done[key]=r
        verify(done.values())
    try:
        reconcile()
        queue = [j for j in todo if j['job'] not in done]
        for j in queue:
            check(not (OUT/'results'/j['job']/'issued.json').exists(),'unresolved issuance '+j['job'])
        refresh('ready')
        with cf.ProcessPoolExecutor(width,mp_context=mp.get_context('spawn')) as pool:
            for b in range(batches):
                pending = [j for j in queue if j['batch']==b]
                while pending or active:
                    while pending and len(active)<width:
                        j = pending.pop(0)
                        key = j['job']
                        d = OUT/'results'/key
                        d.mkdir(exist_ok=True)
                        check(not (d/'issued.json').exists(), 'issued '+key)
                        rt.write(d/'issued.json',dict(job=key,plan=digest,at=rt.now()))
                        active[pool.submit(execute,j,digest)] = key
                    refresh('running')
                    future = next(cf.as_completed(active))
                    key = active.pop(future)
                    result = future.result()
                    check(result['job']==key and result['plan']==digest,'worker mismatch')
                    done[key] = result
                    verify(done.values())
                    refresh('running',last=key)
        reconcile()
        check(len(done)==len(todo),'incomplete results')
        refresh('complete')
    except BaseException:
        reason = traceback.format_exc()
        active.clear()
        try:
            reconcile()
        finally:
            refresh('inspect',error=reason)
        raise

def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('action',choices=('preflight','run'))
    arg.add_argument('--workers',type=int,choices=range(1,9),default=2)
    arg.add_argument('--batches',type=int,choices=range(1,9),default=1,
                     help='Cumulative authorized blocks, each contains four new roots')
    args = arg.parse_args()
    check(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='','requires CPU-only native environment')
    check(OUT==Path('/root/autodl-tmp/iros-train-20261212-01a26974/mech'),'wrong run root')
    check(all(sha(SRC/f)==s for f,s in PIN.items()),'input hashes')
    from mech_native import rt,preflight,rev
    decision = rt.read(SRC/'D001.json')
    check(decision['source_commit']==rev and decision['decision_id']=='IROS-D001' and not decision['real_hardware'],'decision')
    OUT.mkdir(exist_ok=True)
    with (OUT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = design()
        plan['native'] = preflight()
        plan['hashes'] = {f:sha(SRC/f) for f in (*PIN,'D001.json','mech_plan.py','mech_native.py','mech_run.py')}
        rt.seal(OUT/'plan.json',plan)
        digest = sha(OUT/'plan.json')
        check(len(set(j['job'] for j in plan['jobs']))==len(plan['jobs']),'duplicate job')
        state = dict(at=rt.now(),plan=digest,status='passed',new_steps=0,
                     eligible=len(plan['jobs']),rejected=len(plan['rejected']),roots=len(plan['native']['draws']))
        rt.write(OUT/'preflight.json',state)
        print(json.dumps(state),flush=True)
        if args.action=='run':
            (OUT/'results').mkdir(exist_ok=True)
            if (OUT/'state.json').exists():
                previous = rt.read(OUT/'state.json')
                check(previous['authorized_batches']<=args.batches,'cannot drop prior results')
                if previous['authorized_batches']<args.batches:
                    check(previous['state']=='complete' and args.batches==previous['authorized_batches']+1,'check previous block')
            else:
                check(args.batches==1,'start with batch one')
            dispatch(plan,args.workers,args.batches)

if __name__=='__main__':
    main()
