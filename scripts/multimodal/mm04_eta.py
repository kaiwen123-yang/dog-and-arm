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
    E=nums('E/probe/*/seed*/block0/development/*/result.json')+nums('D/main/*/seed*/block*/development/*/result.json')+nums('D/review/*/block*/confirm*/B/reload*/*/result.json')
    return dict(legacy_cases=len(old),legacy_mean=avg(old,10000),A_speed=[q([v for n,v in A if v],qv) for qv in (.1,.5,.9)],
        B_mean=avg([n for n,v in B],7800),new_cases=len(E),new_mean=avg([n for n,v in E],4400),
        new_speed=[q([v for n,v in E if v],qv) for qv in (.1,.5,.9)] if any(v for _,v in E) else [160,325,420])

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

def observed_performance(root, now):
    """Prefer a sufficiently sampled live version; during a stage gap use its most recent active hour."""
    grouped=defaultdict(list)
    paid={}
    first_names={f'ep{i:06d}' for i in range(12)}
    cut=now-3600
    for lane,pattern in [('B','B/L*/seed*/block*'),('D','D/*/*/seed*/block*')]:
        for path in root.glob(pattern):
            if not path.is_dir():continue
            seed=int(path.parent.name[4:]);method=path.parent.parent.name;block=int(path.name[5:])
            state=load(path/'actual.json');pr=load(path/'progress.json')
            totals=Counter();first=[]
            for f in path.glob('episodes/*/result.json'):
                x=load(f);ts=f.stat().st_mtime;steps=x['physics_steps']
                steps_control=x['active']+x['prefix'] if lane=='B' else x['control_intervals']
                totals.update(dict(physics=steps,control=steps_control,episodes=1))
                if lane=='B':
                    totals['legal']+=x['active']-int(x['active']>0 and steps%10!=0)
                    totals['support']+=int(x.get('failure')=='wheel_support')
                source=f.parent/'dispatched.json'
                wall=x.get('wall_s') if lane=='B' else (ts-source.stat().st_mtime if source.exists() else None)
                if wall and 0<wall<600:
                    version=(x.get('collector','one-shot') if lane=='B' else
                             'selected' if (x.get('judge_profile') or {}).get('mode')=='selected' else
                             'prefix-camera' if 'prefix_identical_exposures' in x else 'original')
                    grouped[method].append((ts,seed,steps,wall,version,block))
                if lane=='D' and method in ('M-BC','r59') and f.parent.name[:8] in first_names:
                    first.append((f.parent.name,steps,steps_control))
            first.sort()
            if lane=='D':
                # An interrupted legacy attempt can have paid steps outside the retained replay.
                debit=sum(load(f).get('control_intervals',0) for f in path.glob('episodes/*/previous_attempt.json'))
                controls=max(state.get('control_intervals',0),totals['control']+debit)
            else:controls=totals['control']
            paid[f'{method}.{seed}.{block}']=dict(physics_steps=totals['physics'],episodes=totals['episodes'],
                control=controls,legal=totals['legal'] if lane=='B' else state.get('student_transitions',0),
                early_support=totals['support'],ppo_updates=pr.get('ppo_updates'),updates=state.get('updates',{}),
                completed=(path/'result.json').exists() if lane=='B' else state.get('state')=='completed',
                eval_paid=sum(1 for _ in path.glob('evaluation/*/result.json')) if lane=='B' else
                          sum(1 for part in ('development','regression') for _ in (path/part).glob('*/result.json')),
                first12_steps=sum(x[1] for x in first),first12_members=len(first),sealed=(path/'common-bc-first12.json').is_file())
    rates={}
    for method,items in grouped.items():
        latest=max(x[0] for x in items)
        target=now if sum(x[0]>cut for x in items)>=24 else latest
        recent=[x for x in items if x[0]>=target-3600]
        if len(recent)<24:recent=sorted(items)[-max(24,len(recent)):]
        role=method in ('L-BC','L-PPO')
        preferred=('persistent-v2','persistent-v1') if role else ('selected','prefix-camera','original')
        picked=recent;version='mixed'
        for name in preferred:
            subset=[x for x in recent if x[4]==name]
            if len(subset)>=24 and sum(x[3] for x in subset)>=120:
                picked=subset;version=name;break
        tracks=defaultdict(list)
        for x in picked:tracks[x[1]].append(x)
        rows=[]
        for seed,xs in tracks.items():
            lane_seconds=sum(x[3] for x in xs)
            if len(xs)<8 or lane_seconds<60:continue
            low=min(x[0]-x[3] for x in xs);high=max(x[0] for x in xs)
            credited=sum(x[2] for x in xs)
            rows.append(dict(seed=seed,episodes=len(xs),physics_steps=credited,case_wall_s=lane_seconds,
                active_rate=credited/lane_seconds,calendar_rate=credited/3600,observed_span_s=high-low))
        if not rows:
            lane_seconds=sum(x[3] for x in picked)
            if not lane_seconds:continue
            total=sum(x[2] for x in picked)
            rows=[dict(seed=None,episodes=len(picked),physics_steps=total,case_wall_s=lane_seconds,
                active_rate=total/lane_seconds,calendar_rate=total/3600,observed_span_s=0)]
        fast=.94*q([x['active_rate'] for x in rows],.5)
        # B episodes are parallel within seed: calendar throughput is per seed, not per worker.
        full=[x['calendar_rate'] for x in rows if x['case_wall_s']>=1800 and x['observed_span_s']>=1800]
        mixed_calendar=[]
        if not role:
            # A short new-kernel sample establishes computation rate, not an hour of
            # scheduling availability. Keep each seed's last observed hour as a check.
            for seed in SEEDS:
                stream=[x for x in items if x[1]==seed]
                if not stream:continue
                right=max(x[0] for x in stream)
                hour=[x for x in stream if x[0]>=right-3600]
                byblock=defaultdict(list)
                for row in hour:byblock[row[5]].append(row)
                # The graph separately schedules inter-block reviews and first-12 seals.
                # Use within-block calendar spans; charging the intervening reviews
                # here as well would double-charge the same wall-clock wait.
                span=sum(max(x[0] for x in block)-min(x[0]-x[3] for x in block) for block in byblock.values())
                if len(hour)>=24 and sum(x[3] for x in hour)>=1200 and span>=1500:
                    mixed_calendar.append(sum(x[2] for x in hour)/span)
            calend=full or mixed_calendar
            slow=min(fast,.90*q(calend,.15)) if calend else .66*fast
        else:
            slow=.75*q([x['active_rate'] for x in rows],.25)
        rates[method]=dict(faster=fast,slower=min(fast,slow),production_version=version,seed_observations=rows,
            last_receipt_age_s=now-latest,reference_age_s=now-target,calendar_crosscheck_substeps_s=mixed_calendar)
    return paid,rates


def decisions(root):
    B={}; D={}; grants=[]; logged={}
    for stage,store in [('B',B),('D',D)]:
        for f in (root/stage/'review').glob('*/closed.json'):
            v=load(f)
            if v.get('closed'):store[f.parent.name]=int(v.get('final_block') or v['block'])
        for f in (root/stage/'review').glob('*/block*/*.json'):
            if f.name in ('decision.json','review.json'):
                v=load(f);logged[str(f.relative_to(root))]={k:v.get(k) for k in ('block','next_seeds','approved_next_block','progress_id','consumed_this_block','reason') if k in v}
    for f in root.glob('F/extensions/*/*/seed*/block*.json'):
        grants.append((f.parents[2].name,f.parents[1].name,int(f.parent.name[4:]),int(f.stem[5:])))
    return dict(B=B,D=D,grants=grants,reviews=logged,admission=load(root/'E/admission.json'))


def d_cap(gates,m,s,cap):
    stop=min(cap,gates['D'].get(m,cap))
    for b in range(1,stop+1):
        v=gates['reviews'].get(f'D/review/{m}/block{b}/review.json',{})
        if 'next_seeds' in v and s not in v['next_seeds']:return b
    return stop


def confirmation_snapshot(root):
    issued={}
    for f in (root/'F/confirmation-reservations').glob('*.json'):
        v=load(f);issued[v['key']]=dict(cases=v['cases'],granted=v['granted'],first_success=v.get('first_success',False))
    return issued


def formal_case_counts(root):
    if not (root/'F/blind-open.json').exists():return 0,0
    counts=Counter()
    for f in root.glob('F/formal-run/B/formal/*/result.json'):
        ident=load(f.parent/'identity.json')
        if 'candidate' in ident:counts[ident['candidate']['implementation']]+=1
    return counts['legacy'],counts['residual']


def scenario(root,paid,e,eb,db,wm,fast,workers,rates,gates,issued):
    cfg=lambda a,b:a if fast else b
    tag='faster' if fast else 'slower'; tasks={};training_steps=0
    def add(key,wall,n=1,gpu=0,deps=()):
        tasks[key]=(max(0,wall),n,gpu,list(deps));return key
    def row(m,s,b):return paid.get(f'{m}.{s}.{b}',{})
    def speed(m):
        if m in rates:return rates[m][tag]
        if m=='M-RL-WM':return speed('M-RL')
        # An early forecast may lack measurements of one variant.
        comparables=[v[tag] for k,v in rates.items() if k.startswith('L-')==m.startswith('L-')]
        if comparables:return min(comparables)
        raise ValueError('No measured native training pace yet for '+m)
    def ev(n):return max(0,n)*e['new_mean']*cfg(1,1.35)/e['new_speed'][2 if fast else 0]
    ordinary_used=sum(v['cases'] for v in issued.values() if v['granted'] and not v['first_success'])
    unreserved=max(0,571-ordinary_used)
    pending_B=[m for m in ('L-BC','L-PPO') if m not in gates['B']]
    Bconfirm=min(unreserved,cfg(12,60)*len(pending_B));unreserved-=Bconfirm
    Econfirm=0 if gates['admission'] else min(unreserved,cfg(24,144));unreserved-=Econfirm
    B={};Bcaps={}
    for m in ('L-BC','L-PPO'):
        cap=min(eb,gates['B'].get(m,eb));Bcaps[m]=cap
        for s in SEEDS:
            prev=[]
            for b in range(1,cap+1):
                v=row(m,s,b);left=0 if v.get('completed') else 10*max(0,1048576-v.get('control',0))
                training_steps+=left
                n=0 if v.get('completed') else max(0,40-v.get('eval_paid',0))
                B[m,s,b]=add(f'B:{m}:{s}:{b}',(left+n*e['B_mean'])/(2*speed(m)),2,0,prev)
                prev=[B[m,s,b]]
    def prefix_steps(method,seed):
        v=row(method,seed,0 if method=='r59' else 1)
        if v.get('first12_members',0)>=12:return v['first12_steps']
        samples=[v['first12_steps'] for k,v in paid.items() if k.startswith(method+'.') and v.get('first12_members',0)>=12]
        return q(samples,.5 if fast else .9) if samples else 120000
    def split_lane(key,seconds,left,method,seed,state,dep,width=1):
        if state.get('sealed') or state.get('first12_members',0)>=12 or state.get('completed'):
            wait=0
        else:
            wait=min(left,max(0,prefix_steps(method,seed)-state.get('first12_steps',0)))/speed(method)
        early=add(key+':first12',min(seconds,wait),width,0,dep if wait else ())
        tail=add(key,max(0,seconds-wait),width,0,[*dep,early])
        return early,tail
    R={};seals={}
    for s in SEEDS:
        v=row('r59',s,0);left=0 if v.get('completed') else 10*max(0,262144-v.get('control',0));training_steps+=left
        wall=left/speed('r59')+(0 if v.get('completed') else ev(8-v.get('eval_paid',0)))
        seals[s,0],R[s]=split_lane(f'D:r59:{s}',wall,left,'r59',s,v,[])
    probes=[]
    for s in SEEDS:
        path=root/f'E/probe/CF32-current/seed{s}/block0';ck=load(path/'actual.json')
        logs=sorted((path/'updates').glob('[0-9][0-9][0-9][0-9].json'))[-65:]
        gaps=[b.stat().st_mtime-a.stat().st_mtime for a,b in zip(logs,logs[1:])]
        valid=[v for v in gaps if .01<v<20]
        sec=q(valid,.5 if fast else .9) if len(valid)>=10 else cfg(1.4,3.5)
        probes.append(add(f'E:CF32:{s}',0 if gates['admission'] or ck.get('state')=='completed' else
            max(0,512-ck.get('bc_updates',0))*sec+ev(8),2,1))
    admitted=add('E:admission',0 if gates['admission'] else ev(Econfirm)/2+cfg(120,900),2,1,probes)
    methods=('M-BC','M-RL','M-RL-WM') if wm else ('M-BC','M-RL')
    caps={m:{s:d_cap(gates,m,s,db) for s in SEEDS} for m in methods}
    if wm:
        matched_limit=min(*caps['M-BC'].values(),*caps['M-RL'].values())
        e_close=load(root/'E/closed-main-model.json')
        if e_close:matched_limit=min(matched_limit,int(e_close['block']))
        caps['M-RL-WM']={s:min(v,matched_limit) for s,v in caps['M-RL-WM'].items()}
    d={};gate={};Dconfirm=0;reserved_pending=0
    for b in range(1,db+1):
        for m in methods:
            active=[s for s in SEEDS if b<=caps[m][s]]
            if not active:continue
            cohort=[]
            for s in active:
                v=row(m,s,b);left=0 if v.get('completed') else max(0,524288-v.get('control',0))*10;training_steps+=left
                source=min(b-1,caps['M-BC'][s])
                dep=[seals[s,source]] if source==0 or (s,source) in seals else []
                if b>1:dep.append(gate[m,b-1])
                if m=='M-RL-WM':
                    model=add(f'E:block-model:{s}:{b}',0 if load(root/f'E/model/shared/seed{s}/block{b}/actual.json').get('state')=='completed' else cfg(95,550),1,1,[d['M-BC',s,b],admitted])
                    dep.append(model)
                cost=left/speed(m)+(0 if v.get('completed') else ev(8+20*(b%2==0)-v.get('eval_paid',0)))
                if m=='M-RL-WM' and left:cost+=256*cfg(1.4,3.5)
                key=f'D:{m}:{s}:{b}'
                if m=='M-BC':seals[s,b],d[m,s,b]=split_lane(key,cost,left,m,s,v,dep)
                else:d[m,s,b]=add(key,cost,3 if m=='M-RL-WM' else 1,0,dep)
                cohort.append(d[m,s,b])
            path=root/f'D/review/{m}/block{b}';screen=load(path/'screen.json')
            new_asks=0;count=0
            if not (path/'review.json').exists():
                for s in active:
                    if (path/f'confirm{s}.json').exists():continue
                    item=issued.get(f'D-{m}-{s}-block{b}');finished=sum(1 for _ in (path/f'confirm{s}').glob('B/reload*/*/result.json'))
                    if item:
                        remaining=max(0,item['cases']-finished) if item['granted'] else 0
                        count+=remaining;reserved_pending+=remaining
                    elif screen and not screen[str(s)]['request_reload']:continue
                    elif unreserved>=24 and (screen or b==1 or not fast or new_asks==0):
                        unreserved-=24;count+=24;new_asks+=1
            Dconfirm+=count
            if m=='M-RL-WM':cohort.extend(d['M-RL',s,b] for s in active if ('M-RL',s,b) in d)
            gate[m,b]=add(f'F:review:{m}:{b}',ev(count)/max(1,min(3,len(active))),max(1,min(3,len(active))),0,cohort)
    aux_B=add('B:independent-confirm',Bconfirm*e['B_mean']/min(speed('L-BC'),speed('L-PPO'))/2,2,0,B.values())
    success=add('F:possible-first-success',0 if (root/'F/first-success.json').is_file() or (root/'F/formal.json').is_file() else ev(5),1)
    old_done,new_done=formal_case_counts(root);nold=max(0,324-old_done);nnew=max(0,(324 if wm else 216)-new_done)
    old=nold*e['legacy_mean']*cfg(1,1.35)/e['A_speed'][2 if fast else 0]
    efficiency=cfg(.70,.35) if workers==16 else cfg(.95,.75)
    formal=0 if (root/'F/formal.json').is_file() else (old+ev(nnew))/(min(workers,18 if wm else 15)*efficiency)
    add('F:formal',formal,workers,1,[*gate.values(),*R.values(),aux_B,admitted,success])
    wall,chain,peak=schedule(tasks)
    if (root/'F/formal.json').is_file():wall=0
    return dict(hours=round(wall/3600,3),formal_hours=round(formal/3600,3),remaining_formal_cases=nold+nnew,
        remaining_training_physics_budget_substeps=training_steps,critical_chain=chain,peak_reserved_native=peak,
        confirmation_case_assumption=dict(B=Bconfirm,D=Dconfirm,E=Econfirm,ordinary_already_reserved=ordinary_used,
            remaining_already_reserved_D=reserved_pending),
        B_blocks=Bcaps,D_blocks=caps,branch_pace={m:speed(m) for m in ['r59',*methods]},
        first12_physics_steps={s:prefix_steps('M-BC',s) for s in SEEDS},
        assumed_formal_parallel_efficiency=efficiency)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root;repo=Path(__file__).resolve().parents[2]
    now=datetime.now(TZ);deadline=datetime(2026,12,2,22,tzinfo=TZ)
    info,rates=observed_performance(root,now.timestamp());e=eval_facts(root,repo);gates=decisions(root);issued=confirmation_snapshot(root)
    out={};shapes=set();denied={};hours_left=(deadline-now).total_seconds()/3600
    for eb,db,wm,key in ((2,3,False,'early-stop-no-wm'),(2,4,False,'initial-no-wm'),(2,4,True,'initial-with-wm'),(4,8,False,'all-extensions-no-wm'),(4,8,True,'all-extensions-with-wm')):
        if gates['admission'] and bool(gates['admission']['admitted'])!=wm:continue
        if any(b>(eb if stage=='B' else db) for stage,m,s,b in gates['grants']):
            denied[key]='A later block has already been granted';continue
        merged={}
        for fast,name in ((True,'faster'),(False,'slower')):
            rec=scenario(root,info,e,eb,db,wm,fast,16,rates,gates,issued)
            two=scenario(root,info,e,eb,db,wm,fast,2,rates,gates,issued)
            rec['previous_two_worker_formal_hours']=two['formal_hours'];rec['finish_cst']=(now+timedelta(hours=rec['hours'])).isoformat()
            rec['system_20pct_slower']=dict(hours=round(rec['hours']/.8,3),
                finish_cst=(now+timedelta(hours=rec['hours']/.8)).isoformat(),target_slack_h=round(hours_left-rec['hours']/.8,3))
            rec['target_slack_h']=round(hours_left-rec['hours'],3);merged[name]=rec
        shape=json.dumps([rec['B_blocks'],rec['D_blocks']],sort_keys=True)
        if shape in shapes:denied[key]='No distinct eligible continuation remains after actual closures';continue
        shapes.add(shape);out[key]=merged
    result=dict(timestamp=now.isoformat(),target=deadline.isoformat(),hours_until_target=hours_left,
        assumptions=['Planning scenarios, not a probability or a time limit. Faster and slower are demonstrated native speeds with scheduling allowances, without further camera/XML or graph credits.',
        'First-12 dependencies consume a portion of each source block and release downstream work when the same twelve settled members are available. Trained source branches that already have their seals add zero wait.',
        'The native limit is 18 with at most 3 heavy phases and the deployed 25-core cgroup. Formal sixteen-way speed is unmeasured and uses 35%-70% parallel efficiency; two-way uses 75%-95%.',
        'System stress repeats the same workload and dependency model at 80% of throughput. Additional credit is not assigned to an unverified optimization. A delayed or failed job may take longer.'],
        paid_by_branch=info,evaluation_observations=e,observed_production_rates=rates,decisions=gates,omitted_scenarios=denied,scenarios=out)
    windows=sorted((root/'F/performance').glob('*/summary.json'),key=lambda f:f.stat().st_mtime,reverse=True)
    for f in windows:
        measurement=load(f).get('completed_in_window',{})
        throughput=sum(v['physics_substeps_per_s'] for v in measurement.get('lanes',{}).values())
        if throughput>0 and measurement.get('seconds',0)>=60:
            result['aggregate_reference']=dict(file=str(f),substeps_s=throughput)
            for scenario_rows in out.values():
                for projection in scenario_rows.values():
                    projection['joint_training_arithmetic_hours']=round(projection['remaining_training_physics_budget_substeps']/throughput/3600,3)
            break
    result['branch_decisions']={str(f.relative_to(root)):load(f) for f in [root/'E/admission.json',*root.glob('D/review/*/closed.json'),*root.glob('B/review/*/closed.json')] if f.is_file()}
    result['B_paid']={m:{k:sum((v.get(k) or 0) for name,v in info.items() if name.startswith(m+'.')) for k in
                          ('control','legal','episodes','early_support','physics_steps','ppo_updates')} for m in ('L-BC','L-PPO')}
    result['E_actual']={str(f.relative_to(root)):load(f) for f in root.glob('E/*/*/seed*/block*/actual.json')}
    result['scheduler_live']={k:v for k,v in load(root/'F/status.json').items() if k in ('running','native_reserved','heavy_gpu_reserved','heavy_gpu_limit','timestamp')}
    result['forecast_scope']='Paid work is measured. Future continuation requires the registered scientific gates, with each earned progress ID consumed once.'
    target=root/'F/performance/eta-live.json'
    import os
    temp=target.with_name(f'.{target.name}.{os.getpid()}.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(target)
    for key,rows in out.items():print(key,[(r['hours'],r['finish_cst'],r['system_20pct_slower']['finish_cst']) for r in rows.values()])


if __name__=='__main__':main()
