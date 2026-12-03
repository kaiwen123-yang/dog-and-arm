"""Paired OBS development, independent conditional starts, freeze and one-time test admission."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
import sys
from math import sqrt
from scripts.multimodal.obs_budget import REPO,REG,read,put,guard,digest,result_root
from scripts.multimodal.obs_native import draw,legacy_draw
from scripts.multimodal.mm05_common import PUBLIC,TASKS

METHODS=('O-ANA','V-ANA')
SEEDS=(1701,1702,1703)
def ci(n,k):
    if not n:return None
    p=k/n;z=1.95996398454
    a=1+z*z/n;mid=(p+z*z/(2*n))/a;delta=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/a
    return [max(0.,mid-delta),min(1.,mid+delta)]
def summarize(paths):
    rows=[read(p) for p in paths]
    def sub(part):
        n=len(part);ok=sum(bool(x['success']) for x in part)
        return dict(n=n,full=ok,full_Wilson95=ci(n,ok),events=sum(x['ordered_event_count'] for x in part),
                reach=sum(x['ordered_event_count']>=1 for x in part),settle=sum(x['ordered_event_count']>=2 for x in part),
                grip=sum(x['ordered_event_count']>=4 for x in part),reasons=dict(Counter((x.get('first_failure') or {}).get('reason','complete' if x['success'] else 'truncated') for x in part)))
    score=sub(rows);score['by_task']={f'{s}{g}':sub([x for x in rows if x.get('side')==s and x.get('goal')==g]) for s,g in TASKS}
    return score

def locked(path,body):
    with guard(path.with_suffix('.lock')):
        if path.exists() and read(path)!=body:raise ValueError('Frozen artifact drift: '+str(path))
        if not path.exists():put(path,body)
def run_suite(root,policy,where,cases,role,category,workers):
    where=Path(where);where.mkdir(parents=True,exist_ok=True)
    spec=where/'spec.json'
    locked(spec,dict(role=role,cases=cases))
    if cases and not (where/'complete.json').is_file():
        subprocess.run([sys.executable,'-u','-m','scripts.multimodal.obs_rollout','suite','--root',str(root),
            '--policy',str(policy),'--spec',str(spec),'--out',str(where),'--workers',str(workers),'--category',category],check=True)
    paths=sorted(where.glob('[0-9][0-9][0-9][0-9]/result.json'))
    if len(paths)!=len(cases):raise ValueError(('Incomplete suite',where,len(paths),len(cases)))
    out=dict(policy=str(policy),sha256=digest(policy),role=role,cases=[str(p) for p in paths],**summarize(paths))
    put(where/'score.json',out)
    return out
def look(root):return read(root/'A/selection.json')['selected']
def frame_cases(jobs):return [dict(job=j,id=j['id'],origin='frame0') for j in jobs]
def jobs(root,m,role,split,n):
    return [draw(split,i)|dict(method=m,role=role,look=look(root)) for i in range(n)]
def path(root,m,s,r):return root/f'C/{m}/{s}/r{r}/deploy.pt'
def dev(root,m,s,r,w):
    ds=root/f'F/dev/{m}/{s}/r{r}'
    run_suite(root,path(root,m,s,r),ds,frame_cases(jobs(root,m,'development','development',128 if r==4 else 32)),
              'development','development',w)
def comparison_methods(root):
    a=read(root/'A/estimator-selection.json')
    if a is None:raise ValueError('Wait for bounded perception decision')
    v=read(root/'F/visual-admission.json')
    if v is None:raise ValueError('Wait for actual Oracle navigation decision')
    return METHODS if v['admitted'] else ('O-ANA',)
def candidates(root):
    selected=[]
    for m in comparison_methods(root):
        for s in SEEDS:
            scores=[]
            for r in range(5):
                p=root/f'F/dev/{m}/{s}/r{r}'
                d=read(p/'score.json')
                if not d or d['sha256']!=digest(path(root,m,s,r)):raise ValueError('Required development suite or exact deploy digest missing')
                # The first 32 draws are the common selection panel at every checkpoint.
                v=summarize(d['cases'][:32])
                scores.append(((v['full'],v['events'],v['settle'],-r),r))
            rank,r=max(scores);policy=path(root,m,s,r)
            selected.append(dict(method=m,seed=s,round=r,rank=list(rank),policy=str(policy),sha256=digest(policy)))
    return selected
def scientific_sources():
    # Include the actual plant/judge, expert/numerical action, input and scoring definitions.
    modules=['obs_native','obs_look','obs_actor','obs_frames','obs_training_data','obs_rollout','obs_rollout_worker',
             'obs_estimator','obs_suffix_camera','obs_eval','obs_followthrough','obs_formal_teacher','obs_teacher','obs_learn']
    paths=['scripts/multimodal/'+m+'.py' for m in modules]
    paths+=['learning/multimodal/judge.py','scripts/multimodal/mm03_adapter.py','scripts/multimodal/correction_teacher.py',
            'scripts/multimodal/mm03_b_physics.py','scripts/multimodal/collect_feasibility.py','scripts/p6_scene.py']
    return {name:digest(REPO/name) for name in paths}
def verify_freeze(root):
    f=read(root/'F/frozen.json')
    if not f or f['protocol']!=digest(REG) or f['sources']!=scientific_sources():raise ValueError('Frozen scientific code or protocol drift')
    for name,sha in f['sensor_and_plant'].items():
        if digest(root/name)!=sha:raise ValueError('Changed native estimator/observation/plant: '+name)
    if f['look']!=look(root):raise ValueError('Changed frozen sustained-look selection')
    return f
def freeze(root):
    selected=candidates(root)
    if (root/'F/frozen.json').exists():return
    locked(root/'F/frozen.json',dict(packages=selected,protocol=digest(REG),look=look(root),
           sources=scientific_sources(),sensor_and_plant={n:digest(root/n) for n in
           ['A/kinematic.json','A/selection.json','A/estimator-selection.json','B/native-models/pull.mjb','B/native-models/push.mjb']}, 
           selection='Same first 32 development draws for each checkpoint, full success then ordered events then settle, earliest tie. Final round additionally measured on all 128.'))
def formal(root,m,s,w):
    frozen=verify_freeze(root);a=next(x for x in frozen['packages'] if x['method']==m and x['seed']==s)
    policy=Path(a['policy']);assert digest(policy)==a['sha256']
    where=root/f'F/formal/{m}/{s}'
    case=frame_cases([draw('test',i)|dict(look=frozen['look'],method=m,role='frozen') for i in range(100)])
    new=run_suite(root,policy,where/'new-test',case,'new-test','frozen',w)
    old=frame_cases([legacy_draw(sc,side,goal)|dict(method=m,role='legacy-public',look=frozen['look']) for sc in PUBLIC for side,goal in TASKS])
    public=run_suite(root,policy,where/'legacy-public',old,'legacy-public','frozen',w)
    put(where/'summary.json',dict(method=m,seed=s,test=new,public=public))

def conditional(root,m,s,w):
    # Use actual settled exits from the 128 locked dev starts and matched same-interface teacher snapshots.
    frozen=verify_freeze(root)
    a=next(x for x in frozen['packages'] if x['method']==m and x['seed']==s);policy=Path(a['policy'])
    src=root/f"F/dev/{m}/{s}/r{a['round']}"
    out=root/f'F/conditional/{m}/{s}'
    for kind,files in [('teacher',sorted((root/'B/full').glob('*/result.json'))),('upstream-student',sorted(src.glob('*/result.json')))]:
        valid=[];seen=Counter()
        upstream=[read(f) for f in files]
        reached=sum(v['ordered_event_count']>=2 for v in upstream)
        for f in files:
            case=read(f);snap=f.parent/'settled.pkl.zst'
            if not snap.is_file() or case['ordered_event_count']<2:continue
            task=(case['side'],case['goal'])
            if seen[task]>=16:continue
            from scripts.multimodal.obs_native import read_snapshot as saved
            native=saved(snap);j=native['draw'];seen[task]+=1
            valid.append(dict(id=f'{kind}-{len(valid):04}',job=j|dict(method=m,role='conditional'),origin=kind,snapshot=str(snap),upstream_result=str(f)))
        d=run_suite(root,policy,out/kind,valid,'conditional-grasp','conditional',w)
        put(out/kind/'conditional.json',dict(source=kind,opportunities=len(files),actual_settled_exits=sum((f.parent/'settled.pkl.zst').exists() for f in files),
            upstream_unreached=len(upstream)-reached,upstream_frame0_full_success=sum(v['success'] for v in upstream),
            upstream_frame0_denominator=len(upstream),joint_reach_grip_success=sum(v['ordered_event_count']>=4 for v in upstream),
            joint_reach_grip_denominator=len(upstream),attempted=len(valid),grip_success=d['grip'],conditional_grip_rate=d['grip']/len(valid) if valid else None,full_frame0=False))
    put(out/'summary.json',dict(method=m,seed=s,teacher=read(out/'teacher/conditional.json'),student=read(out/'upstream-student/conditional.json')))
def main():
    p=argparse.ArgumentParser();p.add_argument('op',choices=['dev','freeze','formal','conditional']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--method',choices=METHODS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--round',type=int,default=0);p.add_argument('--workers',type=int,default=4)
    x=p.parse_args();r=result_root(x.root)
    if x.op=='freeze':freeze(r)
    elif x.op=='dev':dev(r,x.method,x.seed,x.round,x.workers)
    else:{'conditional':conditional,'formal':formal}[x.op](r,x.method,x.seed,x.workers)
if __name__=='__main__':main()
