"""Offline audit of the five body controllers. No simulation, fitting or scheduling.
Run from the experiment root with python -B src/load_audit.py [--require-complete].
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import math
import os
import tempfile

import numpy as np


S,F,G,M,C = POLICIES = ('station_feedback','fixed_path_feedback','geometric_trigger',
                        'motion_only_trigger','contact_trigger')
LABEL = dict(zip(POLICIES,('驻车','固定路径','几何','仅运动','接触')))
TASKS = ('push15','push25','pull60')
TASK = dict(zip(TASKS,('推 15°','推 25°','拉 60°')))
PROFILES = ('quiet','sustain','release','reverse')
LOAD = dict(zip(PROFILES,('无额外力矩','持续后渐撤','突撤','反向后渐撤')))
PAIRS = [(S,F),(F,G),(G,M),(G,C),(M,C),(F,C),(S,C)]
DT = .002
SEED = 16122026
EXPECTED = '2ef719a81c953b7c2848a366070fadf2ed70996c3ee53912d50cd98e5d4ae5c5'


def check(test,reason):
    if not test:
        raise ValueError(reason)


def sha(payload):
    return sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def key(c):
    return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])


def array(root,k,folder,fields,digest):
    path=root/folder/(k+'.npz')
    with np.load(path,allow_pickle=False) as z:
        data=[z[a] for a in fields]
    check(sha(b''.join(a.tobytes() for a in data))==digest and all(np.isfinite(a).all() for a in data),str(path))
    return data


def sec(steps):
    return round(int(steps)*DT,3)


def first(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def expected_torque(env,profile,ticks):
    # Independent discrete reconstruction of scenarios.torque + experiment.external.
    j=np.arange(ticks)-env['onset']
    ramp=env['ramp']
    cut=ramp+env['duration']
    f=-np.clip((j+1)/ramp,0.,1.)
    if profile=='quiet':
        f.fill(0.)
    elif profile=='release':
        f[j>=cut]=0.
    else:
        sign=1 if profile=='reverse' else -1
        f[j>=cut]=sign*np.clip(1.-(j[j>=cut]-cut-1499)/env['slow_fall'],0.,1.)
    return env['torque_Nm']*f


def measure(root,c,build,wave):
    k=key(c)
    r=read(root/'receipts'/(k+'.json'))
    check(r['id']==k and r['case']==c and r['build']==build,k+' identity')
    task,profile,pol,env=c['task'],c['profile'],c['policy'],c['env']
    check((r['task'],r['profile'],r['env'],r['group'])==(task,profile,env['slot'],c['group']),k+' labels')
    a=r['adaptive']
    check(a['policy']==pol and r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0),k+' verdict')
    if r['pass_strict']:
        check(not r['failure'] and len(r['events'])==13 and r['peak_loaded_N']<=6 and r['tcp_mm']<=5,k+' limits')
    else:
        check(r['failure'] or r['arm_min_rad']<0,k+' failure reason')
    y,=array(root,k,'films',['sample'],r['physical_sha'])
    z,=array(root,k,'contacts',['sample'],r['contact_trace_sha'])
    x,d=array(root,k,'snapshots',['x','door'],r['trace_sha'])
    opening=r['opening']
    n=r['open_steps']
    steps=0 if opening is None else r['steps']-opening
    onset=env['onset']
    off=onset+env['ramp']+env['duration']
    check(n<=steps and r['off_tick']==off and a['has_open']==bool(n),k+' opening')
    check(y.shape[1]==69 and z.shape==(n,9) and x.shape==(r['obs_count'],75) and d.shape[1]==5,k+' shape')
    check(np.array_equal(y[:,0],np.arange(0,r['steps'],10)),k+' 50Hz clock')
    op=y[y[:,65]>0].astype(float)
    check(len(op)==a['ticks'] and a['missing_control_ticks']==0,k+' adaptive clock')
    check(np.array_equal(op[:,0],x[:len(op),0]),k+' force clock')
    idx=op[:,0].astype(int)-(opening or 0)
    check(np.array_equal(z[:,0],np.arange(n)) and np.array_equal(d[:n,0],z[:,0]),k+' 500Hz clock')
    check(np.array_equal(op[:,68],z[idx,7]) and np.array_equal(np.minimum(z[:,5],z[:,6])>.01,z[:,7]),k+' fingers')
    miss=np.flatnonzero(z[:,7]==0)
    check(len(miss)==n-r['both_steps']==r['off_fingers'],k+' contact tally')
    angle=np.degrees(d[:n,1])
    check(np.allclose(angle,z[:,8],rtol=0,atol=1e-5) and
          np.allclose(angle[idx],np.degrees(op[:,32]),rtol=0,atol=1e-5),k+' angle clock')
    torque=expected_torque(env,profile,steps)
    check(abs(float(np.sum(torque))*DT-r['applied_impulse_Nms'])<1e-7 and
          abs(float(np.max(np.abs(torque),initial=0.))-r['applied_peak_Nm'])<1e-8,k+' applied torque')
    check(bool(r['branch'])==(steps>off) and (str(off) in r['marks'])==(steps>off),k+' fork timing')
    check((str(onset) in r['marks'])==(steps>onset),k+' load onset')
    if r['branch']:
        check(r['branch']['prefix']==r['marks'][str(off)],k+' fork digest')
    if n:
        check(r['prefix']==r['marks']['0'] and r['prefix'],k+' opening prefix')
        if pol==S:
            check(a['peak_abs_ref_mm']==0 and a['peak_leg_scale']==0 and not np.any(op[:,66:68]),k+' parked reference')
        else:
            sign=1 if task!='pull60' else -1
            check(sign*a['end_ref_mm']>=-1e-9 and a['peak_abs_ref_mm']<=abs(c['length'])*1000+.0001,k+' path limit')
        if pol in (G,M,C):
            check(a['peak_abs_vff_mm_s']<=10.00001 and a['ticks']>=a['geometric_ticks'],k+' scheduler')
        if pol in (M,C):
            check(a['lead_ticks']<=a['motion_ticks']<=a['ticks'],k+' lead gate')
            if pol==M:
                check(a['lead_ticks']==a['motion_ticks'],k+' motion gate')
            if a['first_lead'] is not None:
                check(abs(sec(a['first_lead']['sample_step']-opening)-a['first_lead_s'])<1e-7,k+' lead time')
    # A 300-ms response requires the whole post-cut window inside OPEN.
    full_window=n>=off+150
    window=d[off:off+150] if full_window else None
    if full_window:
        w=r['window300']
        check(w and abs(w['net_peak_N']-window[:,3].max())<1e-7 and
              abs(w['peak_speed_deg_s']-np.degrees(abs(window[:,2]).max()))<1e-7,k+' post-cut window')
    def time_at(v):
        ix=first(angle>=v)
        return sec(ix) if ix is not None else None
    goal={'push15':15.,'push25':25.,'pull60':60.}[task]
    t1=time_at(goal-2)
    t2=time_at(goal-.45)
    first_trigger=a['first_lead_s']
    first_event=a['first_lead'] or {}
    if not n:
        phase='before_open'
    elif steps<=onset:
        phase='before_onset'
    elif steps<=off:
        phase='before_cut'
    elif n<=off:
        phase='cut_after_open'
    elif not full_window:
        phase='short_window'
    else:
        phase='window300'
    out=dict(id=k,wave=wave,task=task,slot=env['slot'],root=task+'-'+str(env['slot']),policy=pol,profile=profile,
        full=int(r['pass_strict']),both=int(r['pass_strict'] and not len(miss)),failure=r['failure'] or
        ('' if r['pass_strict'] else 'arm_limit'),last=r['last'],events=len(r['events']),phase=phase,
        steps=r['steps'],opening=opening,open_steps=n,open_s=sec(n),total_s=sec(r['steps']),end_deg=r['door_deg'],
        onset_s=sec(onset),cut_s=sec(off),reached_onset=int(n>onset),reached_cut=int(n>off),window300=int(full_window),
        peak_torque_Nm=r['applied_peak_Nm'],impulse_Nms=r['applied_impulse_Nms'],
        peak_N=r['peak_N'],loaded_N=r['peak_loaded_N'],gap_mm=r['tcp_mm'],
        peak_open_N=float(max(d[:n,3])) if n else None,peak_open_s=sec(np.argmax(d[:n,3])) if n else None,
        missing=len(miss),missing_50hz=int(sum(op[:,68]==0)),first_missing_s=sec(miss[0]) if len(miss) else None,
        missing_f1=int(sum(z[miss,5]<=.01)),missing_f2=int(sum(z[miss,6]<=.01)),
        first_missing_deg=float(angle[miss[0]]) if len(miss) else None,
        margin_deg=math.degrees(r['arm_min_rad']),slip_mm_s=1000*r['slip_wheel_xy_z_peak'][0] if n else None,
        pre_cut_peak_N=float(d[:min(n,off),3].max()) if n else None,
        angle_at_cut=float(angle[off]) if n>off else None,
        cut300_speed_deg_s=float(np.degrees(abs(window[:,2]).max())) if full_window else None,
        cut300_gain_deg=float(np.degrees(window[-1,1]-window[0,1])) if full_window else None,
        cut300_force_N=float(window[:,3].max()) if full_window else None,
        cut300_gap_mm=float(window[:,4].max()) if full_window else None,
        tail_start_s=t1,tail_reach_s=t2,tail_s=round(t2-t1,3) if t2 is not None else None,
        first_lead_s=first_trigger,first_lead_before_onset=int(first_trigger is not None and first_trigger<sec(onset)),
        lead_speed_mm_s=first_event.get('speed_mm_s'),lead_estimate_N=first_event.get('x_N'),
        first_lead_gate=first_event.get('gate'),
        first_ref_1mm_s=a['first_ref_1mm_s'],first_body_1mm_s=a['first_body_1mm_s'],first_wheel_s=a['first_wheel_s'],
        geometric_ticks=a['geometric_ticks'],motion_ticks=a['motion_ticks'],lead_ticks=a['lead_ticks'],
        peak_lead_mm=a['peak_lead_mm'],end_ref_mm=a['end_ref_mm'],end_body_mm=a['end_body_mm'],
        peak_wheel_rad_s=a['peak_wheel_rad_s'],peak_leg=a['peak_leg_scale'],wheel_steps=r['wheel_steps'],
        initial=r['initial'],prefix=r['prefix'],digest=r['digest'],source_build=build)
    return out,r,op,d[:n],z


def verify_fork(items,cut):
    # Same policy, same root, different load profiles. All before-cut rows must agree.
    if len(items)<2:
        return None
    base=items[0][1]
    pos=base['off_tick'] if cut else base['case']['env']['onset']
    label='cut' if cut else 'onset'
    if str(pos) not in base['marks']:
        for row,r,*_ in items[1:]:
            check(str(pos) not in r['marks'] and all(r[k]==base[k] for k in
                  ['digest','physical_sha','trace_sha','contact_trace_sha','failure','steps']),row['id']+' pre-'+label)
        return 'ended_early'
    for row,r,op,door,contact in items[1:]:
        check(r['marks'].get(str(pos))==base['marks'][str(pos)],row['id']+' '+label+' prefix')
        if cut:
            check(r['branch']==base['branch'],row['id']+' integration state before branch')
        check(np.array_equal(items[0][3][:pos],door[:pos]) and np.array_equal(items[0][4][:pos],contact[:pos]),
              row['id']+' sampled prefix before '+label)
    return 'verified'


def plan(root,name):
    p=read(root/'delivery'/(name+'.plan.json'))
    check(p['stage']==name and sha(json.dumps(p['sources'],sort_keys=True).encode())==p['build'],name+' build')
    for loc,h in p['sources'].items():
        check(sha((root/loc).read_bytes())==h,name+' source '+loc)
    return p


def equivalence(root):
    verified=[]
    if (root/'delivery/equiv.plan.json').exists():
        p=plan(root,'equiv')
        check(len(p['jobs'])==4 and {(c['task'],c['policy']) for c in p['jobs']}==
              {(task,policy) for task in ('push25','pull60') for policy in (S,F)},'equivalence jobs')
        for c in p['jobs']:
            k=key(c)
            if not (root/'receipts'/(k+'.json')).exists():
                continue
            _,r,*_=measure(root,c,p['build'],'equiv')
            fixed=c['policy']==F
            old=root.parent/'iros-high-20261215' if fixed else root
            prev_id=('check40-' if fixed else 'cmp40w0p0-')+k.split('-',1)[1]
            ancestor=read(old/'receipts'/(prev_id+'.json'))
            check(all(r[f]==ancestor[f] for f in ('initial','opening','prefix','digest','physical_sha',
                'trace_sha','contact_trace_sha','failure','pass_strict','steps')),k+' replay mismatch')
            verified.append(k)
    return verified


def actions(a,b):
    ra,rb=a[0],b[0]
    n=min(len(a[2]),len(b[2]))
    x,y=a[2][:n],b[2][:n]
    check(np.array_equal(x[:,0],y[:,0]),rb['id']+' sample times')
    def times(d,threshold):
        i=first(d>threshold)
        return None if i is None else sec(x[i,0]-ra['opening'])
    out=dict(root=ra['root'],profile=ra['profile'],A=ra['policy'],B=rb['policy'],samples=n,
             digest_equal=ra['digest']==rb['digest'],win=rb['full']-ra['full'],
             both_delta=rb['both']-ra['both'],common_cut=bool(ra['reached_cut'] and rb['reached_cut']),
             common_onset=bool(ra['reached_onset'] and rb['reached_onset']),
             A_early=ra['first_lead_before_onset'],B_early=rb['first_lead_before_onset'])
    if n:
        ref=np.abs(x[:,66]-y[:,66])*1000
        wheel=np.max(np.abs(x[:,[36,40,44,48]]-y[:,[36,40,44,48]]),axis=1)
        body=np.linalg.norm(x[:,1:3]-y[:,1:3],axis=1)*1000
        arm=np.max(abs(x[:,24:30]-y[:,24:30]),axis=1)
        out.update(ref_diff_s=times(ref,.01),wheel_diff_s=times(wheel,.0001),
                   body_diff_s=times(body,.5),arm_diff_s=times(arm,.001),
                   peak_ref_delta_mm=float(ref.max()),peak_body_delta_mm=float(body.max()),
                   peak_wheel_delta_rad_s=float(wheel.max()))
        out['pre_onset_wheel_difference']=bool(out['wheel_diff_s'] is not None and out['wheel_diff_s']<ra['onset_s'])
    return out


def collect(root):
    replays=equivalence(root)
    registry=root/'delivery/load_registry.json'
    if registry.exists():
        check(read(registry)['input_sha256']==EXPECTED,'load_registry mismatch')
    records=[]
    forks=[]
    comparisons=[]
    waves={}
    seen=set()
    plans={}
    for number in range(1,9):
        wave=f'load{number:02d}'
        file=root/'delivery'/(wave+'.plan.json')
        if not file.exists():
            waves[wave]={'planned':False,'verified':0}
            continue
        p=plan(root,wave)
        plans[wave]=p['jobs']
        check(len(replays)==4 and registry.exists(),wave+' missing equivalence checks or registry')
        check(len(p['jobs'])==60==len({key(c) for c in p['jobs']}),wave+' jobs')
        todo=[]
        for task in TASKS:
            jobs=[c for c in p['jobs'] if c['task']==task]
            check(len(jobs)==20 and {(c['policy'],c['profile']) for c in jobs}==
                  {(pol,prof) for pol in POLICIES for prof in PROFILES},wave+' design '+task)
            root_key=task+'-'+str(jobs[0]['env']['slot'])
            check(jobs[0]['env']['slot']==600+number+8*TASKS.index(task),wave+' wrong slot')
            check(root_key not in seen,root_key+' duplicate')
            seen.add(root_key)
            items={}
            for c in jobs:
                same=dict(jobs[0],**{f:c[f] for f in ['policy','profile','group','wheels','posture']})
                check(same==c and c['law']=='p6' and c['wheels']==c['posture']==(c['policy']!=S),key(c)+' intervention')
                if not (root/'receipts'/(key(c)+'.json')).is_file():
                    todo.append(key(c))
                    continue
                t=measure(root,c,p['build'],wave)
                items[c['policy'],c['profile']]=t
                records.append(t[0])
            check(len({(t[0]['initial'],t[0]['prefix'],t[0]['opening']) for t in items.values()})<=1,root_key+' initial')
            for pol in POLICIES:
                group=[items[pol,l] for l in PROFILES if (pol,l) in items]
                loaded=[t for t in group if t[0]['profile']!='quiet']
                if group:
                    forks.append(dict(root=root_key,policy=pol,available=len(group),loaded=len(loaded),
                        onset=verify_fork(group,False),cut=verify_fork(loaded,True),
                        three_loaded_open=len(loaded)==3 and all(t[0]['reached_cut'] for t in loaded),
                        three_loaded_300=len(loaded)==3 and all(t[0]['window300'] for t in loaded)))
            for prof in PROFILES:
                for a,b in PAIRS:
                    if (a,prof) in items and (b,prof) in items:
                        comparisons.append(actions(items[a,prof],items[b,prof]))
        waves[wave]=dict(planned=True,verified=60-len(todo),pending=todo,build=p['build'])
    if len(plans)==8:
        check(sha(json.dumps(plans,sort_keys=True).encode())==EXPECTED,'full design hash')
    check(len({v['build'] for v in waves.values() if v['planned']})<=1,'build drift across waves')
    return records,forks,comparisons,waves,replays


def median(values):
    values=[n for n in values if n is not None]
    return float(np.median(values)) if values else None


def paired_deltas(x,y,k):
    return [b[k]-a[k] for a,b in zip(x,y) if a[k] is not None and b[k] is not None]


def distribution(vals):
    return dict(n=len(vals),median=median(vals),negative=sum(x<0 for x in vals),positive=sum(x>0 for x in vals))


def estimate(data,tasks):
    # Unit is the whole root. All four profiles required on both sides.
    strata=[]
    for task in tasks:
        sub=[np.mean(v) for (t,k),v in data.items() if task==t and len(v)==4]
        if sub:
            strata.append(sub)
    out=dict(roots=sum(map(len,strata)),delta=None,ci95=None)
    if len(strata)==len(tasks):
        out['delta']=float(np.mean([np.mean(v) for v in strata]))
        if min(map(len,strata))>=2:
            rng=np.random.default_rng(SEED)
            z=np.mean([rng.choice(v,(5000,len(v))).mean(1) for v in strata],axis=0)
            out['ci95']=np.quantile(z,[.025,.975]).tolist()
    return out


def compare(rows,actions,tasks,a,b):
    pairs=[(k,v[a],v[b]) for k,v in rows.items() if k[0] in tasks and a in v and b in v]
    out=dict(A=a,B=b,n=len(pairs))
    short=lambda k:str(k[1])+'/'+k[2]
    for j in ['full','both']:
        root=defaultdict(list)
        for (task,slot,prof),x,y in pairs:
            root[task,slot].append(y[j]-x[j])
        out[j]=dict(A=sum(x[j] for k,x,y in pairs),B=sum(y[j] for k,x,y in pairs),
             gain=[short(k) for k,x,y in pairs if x[j]<y[j]],loss=[short(k) for k,x,y in pairs if x[j]>y[j]],
             same_success=sum(x[j] and y[j] for k,x,y in pairs),
             same_failure=sum(int(not x[j] and not y[j]) for k,x,y in pairs),macro=estimate(root,tasks))
    both=[(x,y) for _,x,y in pairs if x['full'] and y['full']]
    out['common_success']={f:distribution(paired_deltas([x for x,y in both],[y for x,y in both],f)) for f in
                            ['open_s','loaded_N','gap_mm','slip_mm_s','margin_deg','tail_s']}
    out['both_exposed_300']={f:distribution([y[f]-x[f] for k,x,y in pairs if k[2]!='quiet' and x['window300']
                            and y['window300']]) for f in ['cut300_speed_deg_s','cut300_gain_deg','cut300_force_N']}
    candidates=[v for v in actions if v['root'].split('-')[0] in tasks and v['A']==a and v['B']==b]
    check(len(candidates)==len(pairs),'pair coverage')
    out['action']=dict(common=sum(v['samples']>0 for v in candidates),equal=sum(v['digest_equal'] for v in candidates),
       **{f:sum(v.get(f) is not None for v in candidates) for f in ['ref_diff_s','wheel_diff_s','body_diff_s','arm_diff_s']},
       median_peak_ref_mm=median(v.get('peak_ref_delta_mm') for v in candidates),
       median_peak_body_mm=median(v.get('peak_body_delta_mm') for v in candidates))
    at_onset=[v for v in candidates if v['profile']!='quiet' and v['common_onset']]
    out['before_onset']=dict(n=len(at_onset),A_only=sum(t['A_early']>t['B_early'] for t in at_onset),
        B_only=sum(t['A_early']<t['B_early'] for t in at_onset),
        wheel_diff=sum(t.get('pre_onset_wheel_difference',False) for t in at_onset),
        distinct_roots=len({t['root'] for t in at_onset}),
        A_only_roots=sorted({t['root'] for t in at_onset if t['A_early']>t['B_early']}))
    return out


def aggregate(rows):
    passed=[x for x in rows if x['full']]
    cut=[x for x in rows if x['window300']]
    return dict(n=len(rows),full=len(passed),both=sum(x['both'] for x in rows),
        before_load=sum(not x['reached_onset'] for x in rows),at_cut=sum(x['reached_cut'] for x in rows),
        complete_window=len(cut),triggers=sum(x['lead_ticks']>0 for x in rows),
        triggered_before_load=sum(x['first_lead_before_onset'] for x in rows),
        reference_1mm=sum(x['first_ref_1mm_s'] is not None for x in rows),
        body_1mm=sum(x['first_body_1mm_s'] is not None for x in rows),
        failures=dict(Counter(x['failure'] for x in rows if not x['full'])),
        medians={k:median(x[k] for x in rows) for k in ['peak_lead_mm','loaded_N','gap_mm','end_body_mm','slip_mm_s']},
        success_medians={k:median(x[k] for x in passed) for k in ['open_s','tail_s','loaded_N','gap_mm','margin_deg']},
        response_medians={k:median(x[k] for x in cut) for k in ['cut300_speed_deg_s','cut300_gain_deg','cut300_force_N']})


def response(rows):
    # Within-policy paired outcomes under identical pre-cut histories.
    groups=defaultdict(dict)
    for r in rows:
        groups[r['root'],r['policy']][r['profile']]=r
    out={}
    for pol in POLICIES:
        triples=[g for (root,p),g in groups.items() if p==pol and all(j in g for j in PROFILES[1:])]
        exposed=[g for g in triples if all(g[j]['reached_cut'] for j in PROFILES[1:])]
        keep=[g for g in exposed if all(g[j]['window300'] for j in PROFILES[1:])]
        out[pol]=dict(triples=len(triples),cut=len(exposed),window=len(keep),
            pre_cut_fail=[g['release']['root'] for g in triples if g['release']['phase'] in
                          ['before_open','before_onset','before_cut'] and not g['release']['full']],
            distinguishable=sum(len({g[j]['digest'] for j in PROFILES[1:]})>1 for g in exposed),
            outcomes={j:sum(g[j]['full'] for g in exposed) for j in PROFILES[1:]},
            response={j:{k:median(g[j][k] for g in keep) for k in
                    ['cut300_speed_deg_s','cut300_gain_deg','cut300_force_N']} for j in PROFILES[1:]})
    return out


def summary(records,forks,actions,waves,replays):
    by=defaultdict(dict)
    for r in records:
        by[r['task'],r['slot'],r['profile']][r['policy']]=r
    panels={}
    for label,tasks in [('all',TASKS),('push',TASKS[:2])]+[(t,(t,)) for t in TASKS]:
        rows=[r for r in records if r['task'] in tasks]
        panels[label]=dict(
          policies={p:aggregate([r for r in rows if r['policy']==p]) for p in POLICIES},
          by_load={l:{p:aggregate([r for r in rows if r['policy']==p and r['profile']==l]) for p in POLICIES} for l in PROFILES},
          pairs={a+'__'+b:compare(by,actions,tasks,a,b) for a,b in PAIRS},
          fork_response=response(rows))
    complete=len(records)==480
    if complete:
        check(len(forks)==120 and len(by)==96 and all(len(v)==5 for v in by.values()),'coverage')
    return dict(status='complete' if complete else 'incomplete',complete=complete,n=len(records),expected=480,
        roots=len(set(r['root'] for r in records)),unique_digests=len(set(r['digest'] for r in records)),
        completed_roots=sum(v==20 for v in Counter(r['root'] for r in records).values()),
        steps=sum(r['steps'] for r in records),replays=replays,plan_sha256=EXPECTED,bootstrap_seed=SEED,
        waves=waves,panels=panels,forks=forks,action_pairs=actions)


def val(x):
    return '—' if x is None else f'{x:.3f}'


def names(xs):
    return '、'.join(xs) or '无'


def macro(v):
    if not v['roots'] or v['delta'] is None:
        return '—'
    ci=v['ci95']
    extra=f" [{100*ci[0]:.1f}, {100*ci[1]:.1f}]" if ci is not None else ''
    return f"{100*v['delta']:+.1f}"+extra+f" ({v['roots']})"


def report(rows,a):
    panels=a['panels']
    pair=lambda label,left,right:panels[label]['pairs'][left+'__'+right]
    primary=pair('push',M,C)
    out=['# 开门外载试验 ｜ 估力参与机身提前量后，动作与结果怎样变化','']
    add=out.append
    if not a['complete']:
        add('**未结算 · incomplete**　尚未完成全部采集。下列数据限已核验回执，缺项未填零，先结束的运行可能集中在短任务或提前失败。应等同一批方法全部齐备再选候选。')
    else:
        t=primary['full']
        alt=pair('pull60',M,C)['full']
        add(f"**完整开发集。** 估力只调节新增机身提前量。两项推门中，仅运动与接触触发分别完成 {t['A']}/{primary['n']}、"
            f"{t['B']}/{primary['n']}。加入估力后救回 {len(t['gain'])} 条，退化 {len(t['loss'])} 条。"
            f"拉门分别完成 {alt['A']}/32、{alt['B']}/32。下面单列强驻车与固定路径、分叉暴露和实发动作。")
    add(f"\n等价性复演通过 {len(a['replays'])}/4，不计入分母。已核验 {a['n']}/480 条，来自 {a['roots']}/24 个任务起点，"
        f"其中 {a['completed_roots']} 个已齐 20 条。共 {a['steps']:,} 个积分步，{a['unique_digests']} 个不同物理历史摘要。"
        '冻结开发清单采用 3 个任务 × 8 个起点 × 4 类输入 × 5 种方法。')
    add('\n[逐格证据](load_cells.csv) · [配对、波次和分叉核验](load_report.json) · [开发集登记](load_registry.json)')
    add('\n## 1　整程与接触\n')
    add('五组沿用相同手端反馈。仅运动和接触组的差异限于机身调度，手端仍可能使用带噪估力和已知几何。'
        '整程需满足原 P6 阶段及关节界限，连续列另要求每个开启子步双指法向载荷均大于 0.01 N。任务分列，失败保留。')
    if not rows:
        add('\n当前尚无可核验的正式运行，不生成胜负或效果估计。')
        return '\n'.join(out)+'\n'
    add('\n| 任务 | 方法 | 整程 | 连续 | 无额外力矩 | 持续后渐撤 | 突撤 | 反向后渐撤 | 成功者开启中位 s | 受载力峰中位 N |')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in TASKS:
        for p in POLICIES:
            v=panels[t]['policies'][p]
            if not v['n']:
                continue
            load=[panels[t]['by_load'][l][p] for l in PROFILES]
            cols=' | '.join(f"{x['full']}/{x['n']}" if x['n'] else '—' for x in load)
            add(f"| {TASK[t]} | {LABEL[p]} | {v['full']}/{v['n']} | {v['both']}/{v['n']} | {cols} | "
                f"{val(v['success_medians']['open_s'])} | {val(v['medians']['loaded_N'])} |")
    add('\n受载力峰按开启和保持段统计，包含提前终止例。失败较早会缩短受载时间，力峰降低不能单独说明控制改善。')
    add('\n## 2　方法间的配对胜负\n')
    add('先按相同任务、母起点和外载配对，再算 B 减 A。宏平均以四个外载下方法都齐备的母起点为单位，'
        '先对外载等权、再对起点等权、最后对任务等权。方括号为分任务按母起点整块重抽 5,000 次的 95% 百分位区间，'
        '圆括号为完整母起点数。任务缺项或每任务不足两个完整母起点时不估相应均值或区间。'
        '每项只有 8 个开发起点，区间可能退化到单点。数值只描述这一组的变异。\n')
    add('| 范围 | A → B | 配对 | 整程通过 A → B | 救回 / 退化 | 整程百分点 | 连续百分点 |')
    add('|---|---|---:|---:|---:|---|---|')
    for label,phrase in [('push','推门等权'),('pull60','拉门')]:
        for left,right in PAIRS:
            v=pair(label,left,right)
            if not v['n']:
                continue
            j=v['full']
            add(f"| {phrase} | {LABEL[left]} → {LABEL[right]} | {v['n']} | {j['A']} → {j['B']} | "
                f"{len(j['gain'])} / {len(j['loss'])} | {macro(j['macro'])} | {macro(v['both']['macro'])} |")
    for t in TASKS:
        v=pair(t,M,C)
        if v['n']:
            j,b=v['full'],v['both']
            add(f"\n- {TASK[t]}，仅运动 → 接触。整程救回 {names(j['gain'])}，退化 {names(j['loss'])}。"
                f"连续救回 {names(b['gain'])}，退化 {names(b['loss'])}。")
    add('\n逐对 ID 用母起点编号和外载名表示。其余方法的胜负、同成同败、共同成功耗时与成本见 JSON。')
    add('\n## 3　真正到达了多少个外载分叉\n')
    add('无额外力矩组仅用于共同加载前校验。其余三组在 onset 起按相同斜坡增加阻力，进入平台，随后在 cut 分叉。'
        '持续组再保持约 3 秒后渐撤，突撤组在一个物理步变为零，反向组转为助力约 3 秒后渐撤。'
        '按实际积分长度重算每例的外载峰值与有符号冲量，并直接核对回执。')
    add('\n每个方法单独比较同起点的三条加载轨迹。到达分叉时核对完整积分状态摘要、控制历史摘要、分叉前状态命令摘要及接触轨迹。'
        '若在分叉前已终止，核对整条物理与观测摘要。提前失败在整程中保留三种预定条件，但不能算三次独立的突撤或反向响应。'
        '下表中后 300 ms 速度为角速度绝对峰值中位数，仅在三条轨迹都覆盖完整开启窗口时统计。\n')
    add('| 任务 | 方法 | 齐备三元组 | 分叉前失败 | 开启中达到分叉 | 完整 300 ms | 持续 / 突撤 / 反向，°/s |')
    add('|---|---|---:|---:|---:|---:|---|')
    for t in TASKS:
        for p in POLICIES:
            v=panels[t]['fork_response'][p]
            if v['triples']:
                speeds=' / '.join(val(v['response'][j]['cut300_speed_deg_s']) for j in PROFILES[1:])
                add(f"| {TASK[t]} | {LABEL[p]} | {v['triples']} | {len(v['pre_cut_fail'])} | {v['cut']} | {v['window']} | {speeds} |")
    loaded=panels['all']['fork_response']
    n0=sum(x['triples'] for x in loaded.values())
    early=sum(len(x['pre_cut_fail']) for x in loaded.values())
    at=sum(x['cut'] for x in loaded.values())
    distinct=sum(x['distinguishable'] for x in loaded.values())
    add(f"\n共 {n0} 个已齐三元组，其中 {early} 个在分叉前失败。{at} 个在开启时到达分叉，"
        f"其中 {distinct} 个后继物理摘要出现差异。后继差异也会由外加载荷本身造成，控制决策是否改变须看同外载的策略配对。")
    add('\n## 4　提前量、轮速和实际机身响应\n')
    add('几何、仅运动、接触三组共享限速和腿姿整形。几何相对固定路径同时改变了整形规则。'
        '下表在两条轨迹共同有效的 50 Hz 时刻逐点比较。判别差异的阈值为纵向参考 0.01 mm、任一轮速命令 0.0001 rad/s、'
        '机身平面位置 0.5 mm、任一臂关节实测角 0.001 rad。阈值只用于离线描述。幅度更小或短于 20 ms 的动作可能未计入。\n')
    add('| 任务 | 对照 | 共同开启 | 参考差 | 轮速实发差 | 机身位置差 | 臂关节差 | 整条物理摘要相同 |')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    for t in TASKS:
        for left,right in [(G,M),(G,C),(M,C)]:
            v=pair(t,left,right)
            d=v['action']
            if v['n']:
                add(f"| {TASK[t]} | {LABEL[left]} → {LABEL[right]} | {d['common']} | {d['ref_diff_s']} | "
                    f"{d['wheel_diff_s']} | {d['body_diff_s']} | {d['arm_diff_s']} | {d['equal']} |")
    add('\n诊断中的“触发”指提前系数超过 0.1。控制是连续函数，未越诊断阈值仍可能有动作。')
    for p in [M,C]:
        quiet=panels['all']['by_load']['quiet'][p]
        l=[r for r in rows if r['policy']==p and r['profile']!='quiet']
        v=aggregate(l)
        findings=[]
        if quiet['n']:
            findings.append(f"无额外力矩组触发 {quiet['triggers']}/{quiet['n']} 条")
        if l:
            findings.append(f"加载组在开始施加力矩前触发 {v['triggered_before_load']}/{v['n']} 条，参考位移至少 1 mm 的有 "
                            f"{v['reference_1mm']} 条，实测至少 1 mm 的有 {v['body_1mm']} 条")
        if findings:
            add(f"\n- {LABEL[p]}。"+'。'.join(findings)+'。')
    pre=pair('all',M,C)['before_onset']
    if pre['n']:
        add(f"\n仅运动与接触都到达加载起始点的 {pre['n']} 对中，{pre['A_only']} 对仅运动已越过提前系数阈值而接触未越过。"
            f"其中涉及 {len(pre['A_only_roots'])} 个不同母起点。两方法在加载开始前已有实发轮速差异的共 {pre['wheel_diff']} 对。"
            '同一母起点的三类加载在此之前完全相同，这些配对不能视为独立事件。')
    add('\n无额外力矩时仍有铰链摩擦、阻尼与惯性。提前动作本身不能认定为误判。实际速度取平面模长，'
        '无法分辨推进和回正。估力使用世界 X 方向，门转过大角度后与阻力方向可能偏离。')
    add('\n## 5　关键个案与末段\n')
    add('以下为事后诊断，先列仅运动与接触整程不同的例子，再列分叉前失败、五法同因失败、末段超时、双指缺载和微小响应。'
        '每类取首个匹配的起点与外载，已列的不重复。所有运行均保留在逐格表。末段取首次到达目标前 2° 至目标前 0.45°，缺测留空。')
    choices={}
    geo_contact={(v['root'],v['profile']):v for v in a['action_pairs'] if v['A']==G and v['B']==C}
    for case in sorted((r for r in rows if r['policy']==C),key=lambda r:(r['slot'],r['profile'])):
        pair_rows=[r for r in rows if r['root']==case['root'] and r['profile']==case['profile']]
        if len(pair_rows)!=5:
            continue
        other=next(r for r in pair_rows if r['policy']==M)
        comparison=geo_contact[case['root'],case['profile']]
        checks=[('加入估力救回',case['full']>other['full']),('加入估力退化',case['full']<other['full']),
                ('分叉前终止',case['profile']!='quiet' and case['phase'] in ('before_cut','before_onset','before_open') and not case['full']),
                ('分叉后五法同因失败',not case['full'] and all(r['reached_cut'] and r['failure']==case['failure'] for r in pair_rows) and case['profile']!='quiet'),
                ('末段超时',case['failure']=='timeout:open' and case['tail_start_s'] is not None),
                ('接触缺载',any(r['missing'] for r in pair_rows)),
                ('几何与接触微小响应',comparison.get('wheel_diff_s') is not None and comparison.get('body_diff_s') is None)]
        for title,active in checks:
            if active and title not in choices and not any(case['id']==r[0] for r in choices.values()):
                choices[title]=(case['id'],pair_rows)
                break
    if choices:
        add('\n| 现象 | 起点与外载 | 方法 | 判决 | 开启 s | 终角 ° | 末段 s | 受载峰 N | 夹偏 mm | 缺载步 | 机身纵移 mm |')
        add('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for title,(_,selected) in choices.items():
            for r in sorted(selected,key=lambda v:POLICIES.index(v['policy'])):
                add(f"| {title} | {r['slot']} / {LOAD[r['profile']]} | {LABEL[r['policy']]} | {r['failure'] or '通过'} | "
                    f"{val(r['open_s'])} | {val(r['end_deg'])} | {val(r['tail_s'])} | {val(r['loaded_N'])} | "
                    f"{val(r['gap_mm'])} | {r['missing']} | {val(r['end_body_mm'])} |")
        if '分叉后五法同因失败' in choices:
            case=choices['分叉后五法同因失败'][1]
            if all(r['failure']=='grip_base_or_handle_error' and r['gap_mm']>5 and r['missing']==0 for r in case):
                add(f"\n- {case[0]['slot']} 在{LOAD[case[0]['profile']]}条件下五种方法均超出 5 mm 夹偏限制，"
                    '但此前双指一直承载。此例应优先核查手端切向误差和轴向退出，不能单从保持接触判断握持稳定。')
        if '几何与接触微小响应' in choices:
            r=choices['几何与接触微小响应'][1][0]
            v=geo_contact[r['root'],r['profile']]
            add(f"\n- {r['slot']} 在{LOAD[r['profile']]}条件下，几何与接触的轮速指令最大差 "
                f"{v['peak_wheel_delta_rad_s']:.6f} rad/s，共同开启期机身平面位移最大差 "
                f"{v['peak_body_delta_mm']:.4f} mm。虽然指令已改变，实测位置差仍小于等于本次 0.5 mm 的诊断阈值。")
    else:
        add('\n当前齐备配对中暂无符合上述筛选的个案。')
    for t in TASKS:
        v=pair(t,M,C)['common_success']
        if v['open_s']['n']:
            add(f"\n- {TASK[t]} 的共同成功样本 {v['open_s']['n']} 对，接触减仅运动的开启时间、末段时间、受载力峰中位差为 "
                f"{val(v['open_s']['median'])} s、{val(v['tail_s']['median'])} s、{val(v['loaded_N']['median'])} N。")
    add('\n共同成功、达到分叉和完整响应窗口都有选择偏差，需与全体整程、提前失败和实际暴露一起判断。'
        '本轮为已知门型上的固定控制开发集，依赖真值几何和阶段。没有更新权重、验证未知门或执行实机。'
        '暂不能把分支触发、提前量、力峰降低或有限开发组中的成功差异外推为总体优势。')
    return '\n'.join(out)+'\n'


def publish(out,rows,a):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['id','task','policy','profile','full','both'])
    w.writeheader()
    w.writerows(rows)
    files={'load_cells.csv':buf.getvalue(),'load_report.md':report(rows,a)}
    a['output_sha256']={f:sha(s.encode()) for f,s in files.items()}
    files['load_report.json']=json.dumps(a,ensure_ascii=False,allow_nan=False,indent=1)+'\n'
    out.mkdir(parents=True,exist_ok=True)
    for name,s in files.items():
        with tempfile.NamedTemporaryFile(mode='wb',delete=False,dir=out,suffix='.part') as f:
            f.write(s.encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,out/name)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path)
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args()
    root=args.root.resolve()
    data=collect(root)
    result=summary(*data)
    publish(args.out or root/'delivery',data[0],result)
    print(json.dumps({k:result[k] for k in ['status','n','roots','completed_roots','steps']}))
    return 2 if args.require_complete and not result['complete'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
