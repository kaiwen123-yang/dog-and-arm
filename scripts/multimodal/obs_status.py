"""Live readout of OBS native cases, supervised updates, resources and publication."""
import argparse
import json
import subprocess
import shutil
import time
from scripts.multimodal.obs_budget import now,read,put,result_root
from scripts.multimodal.obs_publish import accounts

def summary(root):
    b=accounts(root);q=read(root/'F/queue.json',{})
    out=dict(at=now(),run='MM06-OBS',old_retained=read(root/'handoff/old_work_drained.json')['retained'],
             counts=b,active=list(q.get('running',{})),faults=q.get('faults',[]),samples=[],RL_Q_IQL_WM_updates=0)
    for p in sorted(root.glob('C/*/*/r*/progress.json')):
        d=read(p);out['samples'].append({k:d[k] for k in ('method','seed','round','optimizer_updates')})
    return out
def monitor(root):
    previous=None
    while True:
        s=summary(root);free=shutil.disk_usage(root).free
        query=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,nounits,noheader'],text=True)
        gpu=[float(v.strip()) for v in query.splitlines()[0].split(',')]
        cg=root.__class__('/sys/fs/cgroup');cpu=int(dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])
        t=time.monotonic();sub=sum(x['retained_substeps'] for x in s['counts'].values())
        rec=dict(at=s['at'],running=s['active'],gpu_busy_pct=gpu[0],gpu_MiB=gpu[1],power_W=gpu[2],ram_bytes=int((cg/'memory.current').read_text()),
                 disk_free_GiB=round(free/2**30,1),retained_substeps=sub)
        if previous:
            pt,pc,ps=previous
            rec.update(window_s=t-pt,busy_cpu_cores=(cpu-pc)/1e6/(t-pt),retained_substeps_per_s=(sub-ps)/(t-pt))
        previous=(t,cpu,sub)
        with (root/'F/resources.jsonl').open('a') as stream:stream.write(json.dumps(rec)+'\n')
        put(root/'F/resources-summary.json',dict(latest=rec,details='F/resources.jsonl and each native case wall_s, native_s, render_s, io_s; learning and DAgger optimizer/checkpoint/IPC in their receipts.'))
        if (root/'F/complete.json').exists():return
        time.sleep(15)
def display(root):
    s=summary(root);print('D54   MM06-OBS   '+s['at'])
    for name,c in s['counts'].items():print(f"{name:13} attempts {c['attempts']:5d}   retained {c['retained']:5d}   substeps {c['retained_substeps']:,}")
    for d in s['samples']:print(f"{d['method']} {d['seed']} r{d['round']} supervised updates {d['optimizer_updates']}")
    recent=sorted(root.glob('F/dev/*/*/r*/score.json'),key=lambda path:path.stat().st_mtime)
    if recent:
        p=recent[-1];v=read(p);m,seed,round_id=p.relative_to(root/'F/dev').parts[:3]
        print(f"Latest frozen dev: {m} {seed} {round_id}   reach {v['reach']}/{v['n']}   settle {v['settle']}/{v['n']}   full {v['full']}/{v['n']}")
    a=read(root/'F/visual-admission.json')
    if a:print('V-ANA target evidence:',a['A_full_gate'],'  training admitted:',a['admitted'],'  pilot:',a['admit_pilot'])
    print('Running:',', '.join(s['active']));print('Open faults:',s['faults'])
    print('Last GitHub readback:',read(root/'F/published.json',{}).get('commit','pending'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('action',choices=['status','screen','resources']);x=p.parse_args();r=result_root(x.root)
    if x.action=='resources':monitor(r)
    else:
        while True:
            if x.action=='screen':print(chr(27)+'[2J'+chr(27)+'[H',end='')
            display(r)
            if x.action=='status' or (r/'F/complete.json').exists():break
            time.sleep(8)
