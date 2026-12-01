"""Refresh D54's throughput and dependency-based forecast from completed receipts."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import json,math,statistics,time
from pathlib import Path

TZ=timezone(timedelta(hours=8))
SEEDS=(1701,1702,1703)
def load(p):return json.loads(p.read_bytes()) if p.is_file() else {}
def avg(v,default):return statistics.mean(v) if v else default
def q(vals,p):
    vals=sorted(vals);x=(len(vals)-1)*p
    return vals[int(x)]+(vals[math.ceil(x)]-vals[int(x)])*(x-int(x))
def meters(root):
    info={}; now=time.time()
    for lane,pattern in [('B','B/L*/seed*/block*'),('D','D/*/*/seed*/block*')]:
        for path in root.glob(pattern):
            if not path.is_dir():continue
            seed=int(path.parent.name[4:]);method=path.parent.parent.name;block=int(path.name[5:])
            a=load(path/'actual.json');pr=load(path/'progress.json')
            fs=sorted(path.glob('episodes/*/result.json'),key=lambda f:f.stat().st_mtime)
            rs=[(f.stat().st_mtime,load(f)) for f in fs]; v=[x for _,x in rs]
            recent=[(t,x) for t,x in rs if t>=now-900]
            durations=[(tb-ta,b['physics_steps']) for (ta,_),(tb,b) in zip(recent,recent[1:]) if 0<tb-ta<=120]
            live_pace=sum(x[1] for x in durations)/sum(x[0] for x in durations) if len(durations)>=8 and sum(x[0] for x in durations)>=60 else None
            if lane=='B':
                active=sum(x['active'] for x in v); legal=sum(x['active']-int(x['active']>0 and x['physics_steps']%10!=0) for x in v)
                intervals=active+sum(x['prefix'] for x in v)
            else:
                intervals=a.get('control_intervals',0);legal=a.get('student_transitions',0)
            info[f'{method}.{seed}.{block}']=dict(physics_steps=sum(x['physics_steps'] for x in v),episodes=len(rs),control=intervals,legal=legal,
                early_support=sum(x.get('failure')=='wheel_support' for x in v),ppo_updates=pr.get('ppo_updates'),
                completed=(path/'result.json').exists() if lane=='B' else a.get('state')=='completed',recent_physics_s=live_pace,
                recent_seconds=sum(x[0] for x in durations),recent_receipts=len(durations))
    return info

def eval_facts(root,repo):
    def nums(pattern):
        result=[]
        for f in root.glob(pattern):
            j=load(f);n=j.get('physics_steps',0)
            marker=f.parent/'dispatched.json'
            wall=j.get('wall_s') or (f.stat().st_mtime-marker.stat().st_mtime if marker.exists() else None)
            if n:result.append((n,n/wall if wall and wall>.01 else None))
        return result
    reg=load(repo/'results/planning/multimodal_mm04_20261201/registration.json')
    ids={(r['method'],r['seed'],r['round']) for r in reg['legacy_candidates_to_lock']}
    old=[]
    with (repo/'results/multimodal/mm03_20261126/physical_cases.jsonl').open() as f:
        for line in f:
            x=json.loads(line)
            if (x.get('method'),x.get('seed'),x.get('round')) in ids and x.get('use')=='evaluation' and x.get('mode')=='pure' and any(k in str(x.get('partition')) for k in ('regression','development')):old.append(x['physics_steps'])
    A=nums('A/B/diagnostics/*/result.json');B=nums('B/reference/dev/*/result.json')
    E=nums('E/probe/*/seed*/block0/development/*/result.json')
    return dict(legacy_cases=len(old),legacy_mean=avg(old,10000),A_speed=[q([v for n,v in A if v],qv) for qv in (.1,.5,.9)],
        B_mean=avg([n for n,v in B],7800),new_cases=len(E),new_mean=avg([n for n,v in E],4400),
        new_speed=[q([v for n,v in E if v],qv) for qv in (.1,.5,.9)] if E else [160,325,420])

def schedule(tasks):
    t=0;done={};active=[];todo=dict(tasks);peak=0;critical={}
    while todo or active:
        occ=sum(x[2] for x in active); heavy=sum(x[3] for x in active)
        for key,(wall,slots,gpu,needs) in list(todo.items()):
            if all(k in done for k in needs) and occ+slots<=18 and heavy+gpu<=3:
                del todo[key];occ+=slots;heavy+=gpu;end=t+max(.001,wall);active.append((end,key,slots,gpu))
                critical[key]=(max(needs,key=lambda k:done[k]) if needs else None)
        if not active:raise RuntimeError(('cycle',list(todo)[:4]))
        peak=max(peak,occ);t=min(x[0] for x in active)
        for end,key,_,_ in active:
            if end<=t:done[key]=end
        active=[x for x in active if x[0]>t]
    chain=[];key=max(done,key=done.get)
    while key:
        chain.append(key);key=critical[key]
    return t,chain[::-1],peak

def scenario(root,info,e,eb,db,wm,fast,confirm_cap,workers):
    cfg=lambda a,b:a if fast else b
    tasks={}; serial_credit=0;training_steps=0;paid=info
    stats=load(root/'F/performance/after-full/summary.json')
    measured=stats['completed_in_window']['lanes']
    basis={k:v['physics_substeps_per_s']/max(1,stats['sampled_native_active_by_lane'][k]['mean']) for k,v in measured.items()}
    def add(k,sec,n=1,g=0,need=()):
        tasks[k]=(max(0,sec),n,g,list(need));return k
    def row(m,s,b):return paid.get(f'{m}.{s}.{b}',{})
    def pace(m,default):
        p=[v['recent_physics_s'] for k,v in info.items() if k.startswith(m+'.') and v['recent_physics_s']]
        return min(max(default*.6,q(p,.7 if fast else .25)),default*1.45)*cfg(1,.85) if p else default*cfg(1,.85)
    def ev(n):return n*e['new_mean']*cfg(1,1.35)/e['new_speed'][2 if fast else 0]
    method_paces={m:pace(m,basis['D']) for m in ('r59','M-BC','M-RL','M-RL-WM')}
    method_paces['M-RL-WM']=method_paces['M-RL']
    B={}
    for m in ('L-BC','L-PPO'):
        for s in SEEDS:
            prev=[]
            for b in range(1,eb+1):
                v=row(m,s,b);left=0 if v.get('completed') else 10*max(0,1048576-v.get('control',0))
                training_steps+=left;speed=pace(m,basis['B']*2)
                # 2 natives per learner. Some seeds produce very short failed cases.
                factor=cfg(1,.8) if m=='L-PPO' else 1
                key=add(f'B:{m}:{s}:{b}',left/(speed*factor)+(0 if v.get('completed') else 40*e['B_mean']/(basis['B']*2)),2,0,prev)
                prev=[key];B[m,s,b]=key
    R={}
    for s in SEEDS:
        v=row('r59',s,0);left=0 if v.get('completed') else 10*max(0,262144-v.get('control',0));training_steps+=left
        R[s]=add(f'D:r59:{s}',left/method_paces['r59']+(0 if v.get('completed') else ev(8)))
    probes=[]
    for s in SEEDS:
        ck=load(root/f'E/probe/CF32-current/seed{s}/block0/actual.json')
        files=sorted((root/f'E/probe/CF32-current/seed{s}/block0/updates').glob('[0-9][0-9][0-9][0-9].json'),key=lambda p:p.name)
        recent=files[-65:];deltas=[b.stat().st_mtime-a.stat().st_mtime for a,b in zip(recent,recent[1:])]
        gaps=[d for d in deltas if .01<d<20]
        seconds=q(gaps,.5 if fast else .9) if len(gaps)>=10 else cfg(1.4,3.5)
        probes.append(add(f'E:CF32:{s}',(max(0,512-ck.get('bc_updates',0))*seconds+ev(8)) if ck.get('state')!='completed' else 0,2,1))
    nB=cfg(24,120);nE=cfg(24,144)
    if (root/'E/admission.json').exists():nE=0
    aux_E=add('E:independent-confirm',ev(nE)/2,2,0,probes)
    admitted=add('E:admission',cfg(120,900) if not (root/'E/admission.json').exists() else 0,2,1,[aux_E])
    d={};gate={};conf_used=0
    for b in range(1,db+1):
        for m in (('M-BC','M-RL','M-RL-WM') if wm else ('M-BC','M-RL')):
            cohort=[]
            for s in SEEDS:
                v=row(m,s,b);left=0 if v.get('completed') else max(0,524288-v.get('control',0))*10;training_steps+=left
                dep=[]
                # Main requires r59's archived first 12 episodes, not full short-line completion.
                if not (root/f'D/r59/r59/seed{s}/block0/episodes/ep000011/result.json').is_file():dep.append(R[s])
                if b>1:dep += [gate[m,b-1],d['M-BC',s,b-1]]
                if m=='M-RL-WM':
                    model=add(f'E:block-model:{s}:{b}',cfg(95,550),1,1,[d['M-BC',s,b],admitted])
                    dep+=[model]
                raw=left/method_paces[m]
                # No credit in slow case. In fast case bound the XML/MJB saving per episode.
                reference=row(m,s,1) or row('M-RL',s,1);avg_ep=reference.get('physics_steps',0)/max(1,reference.get('episodes',0))
                credit=min(raw*.20,left/max(2000,avg_ep)*3.52) if fast else 0
                serial_credit+=credit
                cost=raw-credit + (0 if v.get('completed') else ev(8+(20 if b%2==0 else 0)))
                if m=='M-RL-WM' and left:cost+=256*cfg(1.4,3.5)
                d[m,s,b]=add(f'D:{m}:{s}:{b}',cost,3 if m=='M-RL-WM' else 1,0,dep);cohort.append(d[m,s,b])
            count=min(max(0,confirm_cap-conf_used),72 if b==1 or not fast else 24)
            conf_used+=count
            if (root/f'D/review/{m}/block{b}/review.json').exists():count=0
            if m=='M-RL-WM':cohort.extend([d['M-RL',s,b] for s in SEEDS])
            gate[m,b]=add(f'F:review:{m}:{b}',ev(count)/3,3,0,cohort)
    # B independent engineering confirmations and E confirmation share the same ceiling.
    if all((root/f'B/review/{m}/closed.json').exists() for m in ('L-BC','L-PPO')):nB=0
    aux_B=add('B:independent-confirm',nB*e['B_mean']/basis['B']/2,2,0,B.values())
    reload_success=add('F:possible-first-success',ev(5) if not (root/'F/first-success.json').exists() else 0,1,0,[])
    old_wall=324*e['legacy_mean']*cfg(1,1.35)/e['A_speed'][2 if fast else 0]
    new_wall=ev((324 if wm else 216))
    efficiency=cfg(.70,.35) if workers==16 else cfg(.95,.75)
    # Final package jobs were scheduled as whole packages. No more packages than candidates.
    real_workers=min(workers,18 if wm else 15)
    formal=(old_wall+new_wall)/(real_workers*efficiency)
    final=add('F:formal',formal,workers,1,[*gate.values(),*R.values(),aux_B,admitted,reload_success])
    wall,chain,peak=schedule(tasks)
    return dict(hours=round(wall/3600,2),formal_hours=round(formal/3600,2),joint_training_arithmetic_hours=round(training_steps/sum(v['physics_substeps_per_s'] for v in measured.values())/3600,2),
        remaining_training_physics_budget_substeps=training_steps,critical_chain=chain,peak_reserved_native=peak,confirmation_case_assumption=dict(B=nB,D=conf_used,E=nE),
        branch_pace=method_paces,fast_cache_lane_seconds_removed=round(serial_credit),assumed_formal_parallel_efficiency=efficiency)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    root=args.root; repo=Path.cwd(); info=meters(root);e=eval_facts(root,repo);out={}
    for eb,db,wm,key in ((2,3,False,'early-stop-no-wm'),(2,4,False,'initial-no-wm'),(2,4,True,'initial-with-wm'),(4,8,False,'all-extensions-no-wm'),(4,8,True,'all-extensions-with-wm')):
        admission=load(root/'E/admission.json')
        if admission and bool(admission['admitted'])!=wm:
            continue
        out[key]={}
        for fast,name in ((True,'faster'),(False,'slower')):
            cap=576-(24+24+5 if fast else 120+144+5)
            rec=scenario(root,info,e,eb,db,wm,fast,cap,16)
            orig=scenario(root,info,e,eb,db,wm,fast,cap,2)
            rec['previous_two_worker_formal_hours']=orig['formal_hours']
            out[key][name]=rec
    now=datetime.now(TZ); deadline=datetime(2026,12,2,22,tzinfo=TZ)
    result=dict(timestamp=now.isoformat(),target=deadline.isoformat(),hours_until_target=(deadline-now).total_seconds()/3600,
        assumptions=['Planning envelope, not a confidence interval. Case lengths and selected extensions are unknown. Deadline is not a kill time.',
        'Discrete nonpreemptive tasks share 18 native reservations, at most three heavy GPU phases; measured concurrent rates incorporate 25-core CPU quota. D native trainings share GPU intermittently, rather than reserving entire GPU slots.',
        'No threshold, budget, network or worker speed is modified. All cached-model speed credits are provisional, bounded and applied only in the faster scenario.',
        'Formal sixteen-way scaling is unmeasured. 35%-70% efficiency against measured serial per-case throughput. Two-worker comparison uses 75%-95%.',
        'Weak or missing data: E public development subset proxies new formal lengths; 132 historical public episodes proxy legacy official conditions. No held-out outcomes accessed.',
        'Assumes no prolonged hardware errors or interruption; eligibility and case heterogeneity can shorten or extend the range.'],paid_by_branch=info,evaluation_observations=e,scenarios=out)
    for estimates in out.values():
        for r in estimates.values():r['finish_cst']=(now+timedelta(hours=r['hours'])).isoformat()
    result['E_actual']={str(f.relative_to(root)):load(f) for f in sorted((root/'E').glob('*/*/seed*/block*/actual.json'))}
    result['B_paid']={}
    for method in ('L-BC','L-PPO'):
        cohort=[v for k,v in info.items() if k.startswith(method+'.')]
        result['B_paid'][method]={k:sum((r.get(k) or 0) for r in cohort) for k in ('control','legal','episodes','early_support','physics_steps','ppo_updates')}
    result['branch_decisions']={str(p.relative_to(root)):load(p) for p in [root/'E/admission.json',*(root/'D/review').glob('*/closed.json'),*(root/'B/review').glob('*/closed.json')] if p.exists()}
    result['scheduler_live']= {k:v for k,v in load(root/'F/status.json').items() if k in ('running','native_reserved','heavy_gpu_reserved','heavy_gpu_limit','timestamp')}
    result['forecast_scope']='Conditional scenarios, including alternatives that actual admission/closure decisions can subsequently rule out. Not a guarantee or an automatic stop rule.'
    dest=root/'F/performance/eta-live.json';temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(dest)
    for k,v in out.items():print(k,[(x['hours'],x['finish_cst'],x['formal_hours'],x['previous_two_worker_formal_hours'],x['joint_training_arithmetic_hours']) for x in v.values()])

if __name__=='__main__':main()
