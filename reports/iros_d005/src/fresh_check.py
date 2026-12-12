"""Read-only D005 10new verification. JSON to stdout, no dispatch, writes or physics.

Usage after sourcing env.sh: python -B "$F/src/fresh_check.py" [--complete]
An unsealed or incomplete task is explicitly missing. Integrity errors are
listed separately. --complete exits nonzero when either category is nonempty.
"""
import hashlib
import json
import sys
from collections import Counter

import numpy as np
from native5_check import F,read,sha,load,same,first


PLAN=F/'plans/10new.json'
DIGEST='0269d7b1b78d53f25b21d07068b771ce83c3d1b7449a0d3f766cfa5470739bc7'
PHASES=('approach_base','settle','reach_handle','grasp','open','hold','release',
        'retreat_arm','post_release_hold','stow','retreat_base','final')
COUNT=(30,500,30,100,75,250,75,75,1500,75,30,1500)
TIMEOUT=(32,7,16,5,55,7,6,8,8,10,32,8)
TASKS=('pull15','pull25','push15','push25')
LEVELS={'lo':.1,'mid':1.6,'hi':3.2}


def peak(x):
    return float(x.max()) if len(x) else None


def longest(mask):
    gaps=np.flatnonzero(~np.r_[False,mask,False])
    return int(np.diff(gaps).max()-1)


def grade(r,a,task):
    c,s,f,w,u,l=[a[k] for k in ('control','sensor','signals','wheel','applied','low')]
    frames=a['exposure']
    n,m=len(s),len(f)
    assert not r['truncated'] and r['hidden_invariance']==n
    assert same(s[:,-2],(.02*np.arange(n)).astype(s.dtype))
    assert same(s[:,-1],(.1*(np.arange(n)//5)).astype(s.dtype))
    assert same(frames[:,0],5*np.arange(len(frames)))
    assert r['frames']==len(frames)==len(a['image_sha'])
    assert all(len(x)==64 for x in a['image_sha'])
    assert same(s[frames[:,0].astype(int),-1],s[frames[:,0].astype(int),-2])
    hits=np.flatnonzero(c[:,7]>0)
    permit=int(hits[0]) if len(hits) else None
    assert permit==(r['entry'] or {}).get('tick')
    if permit is not None:
        assert permit==frames[-1,0] and c[permit,5] and np.all(c[permit:,7])
    early=bool(permit is not None and f[permit*10,0]<2)
    assert early==r['early']
    e2=r['event_log'][1]['end_step'] if r['events']>=2 else None
    assert same(l[:,30:46].clip(-1,1).astype('f'),l[:,46:62])
    assert np.isfinite(a['drive']).all() and np.max(abs(l[:,46:]))<=1
    assert np.isfinite(s).all() and (c[:,0]==np.arange(n)).all()
    assert same(w[:,12:16],w[:,:4]>=1.) and same(f[:,17],w[:,12:16].all(1))
    support=f[:,17]==1
    slip=np.hypot(np.nan_to_num(w[:,4:8]),np.nan_to_num(w[:,8:12])).max(axis=1)
    load=np.isin(f[:,0],(4,5))
    pre=f[:,0]<4
    no_contact=f[:,18]<=.01
    bilateral=(f[:,11:13]>.01).all(1)
    assert same(bilateral,f[:,6])
    zone=(f[:,4]<=.020)&(f[:,5]<=2.)
    reach=np.abs(f[:,3]-int(task[-2:]))<=2.
    grasp=bilateral & (f[:,7]>=.012) & (f[:,7]<=.035) & (f[:,2]<=.005)
    stable=zone & support & (w[:,17]<.005)
    prohibited=load & (~zone | (f[:,1]>6.) | (f[:,2]>.005))
    assert not prohibited[:-1].any() and not (prohibited[-1] and r['full'])
    # Re-test every stored necessary condition over its entire continuous
    # acceptance interval. Native-only fields (e.g. 500 Hz yaw rate) are
    # available through the original judge's receipt, not the trace.
    valid=[zone & (f[:,4]<.010) & (f[:,5]<1.),stable,
           zone & (f[:,2]<=.005),grasp,reach & bilateral,
           reach & grasp & stable & (abs(f[:,13])<.01),
           no_contact,no_contact,no_contact & stable & reach,no_contact,
           no_contact & (f[:,5]<1.),no_contact & support & reach & (w[:,17]<.005)]
    start=0
    for i,ev in enumerate(r['event_log']):
        end=ev['end_step']
        assert ev['phase']==PHASES[i] and abs(ev['time_s']-end*.002)<1.e-7
        assert COUNT[i]<=end-start<=500*TIMEOUT[i] and abs(ev['continuous_ready_s']-.002*COUNT[i])<1.e-7
        assert valid[i][end-COUNT[i]:end].all(),(i,'dwell')
        for k,col in [('net_door_n',1),('tcp_handle_m',2),('hinge_deg',3),('station_error_m',4),('heading_error_deg',5)]:
            assert abs(ev[k]-f[end-1,col])<1e-8,(i,k)
        start=end
    violations=[]
    if not r['full']:
        z=r['first_failure']
        assert z['step']==m and z['phase']==PHASES[r['events']] and r['failure']==z['reason']
        assert abs(f[-1,1]-z['net_door_n'])<1e-8 and abs(f[-1,2]-z['tcp_handle_m'])<1e-8
        if r['failure']=='grip_base_handle_or_load_limit':
            if f[-1,1]>6:violations.append('net_force')
            if f[-1,2]>.005:violations.append('TCP')
            if not zone[-1]:violations.append('zone')
            assert violations
        else: violations.append(r['failure'])
    assert violations==r['violations'] and r['unsupported']==int((~support).sum())
    slide=longest(np.isin(f[:,0],(3,4,5,6)) & (slip>.025))
    if r['full']:
        assert longest(~support)<50 and longest(load & ~bilateral)<75 and slide<100 and w[:,16].max()<5.
    aux=a['aux']
    band=None
    if task.startswith('pull') and 'band' in r['cfg']:
        ticks=np.flatnonzero(aux[:,0]==55)
        t=int(ticks[0]) if len(ticks) else None
        if t is not None:
            assert same(aux[t-6:t,0],np.arange(49,55))
            band=float(np.median(aux[t-6:t,4]))
            assert abs(r['detail']['band_measurement']-band)<1.e-10
            assert r['detail']['band_trigger']==(55 if 1.10<=band<=3.35 else None)
    touch=np.flatnonzero(support)
    initial=int(touch[0]) if len(touch) else m
    return dict(trace=r['trace'],steps=m,decisions=n,frames=len(frames),
        permit=permit,early=early,early_ms=2*(e2-10*permit) if early and e2 is not None else 0,
        full=r['full'],events=r['events'],event_steps=[ev['end_step'] for ev in r['event_log']],
        violations=violations,unsupported=int((~support).sum()),max_unsupported_streak=longest(~support),
        initial_unsupported_steps=initial,later_unsupported_steps=int((~support[initial:]).sum()),
        loaded_unsupported_steps=int((~support[load]).sum()),
        slip_peak_m_s=peak(slip),wheel_slip_violation_streak=slide,abs_tilt_peak_deg=peak(w[:,16]),
        lost_bilateral_loaded=int((load & ~bilateral).sum()),peak_N=peak(f[:,1]),
        pre_E4_peak_N=peak(f[pre,1]),noncontact_peak_N=peak(f[no_contact,1]),noncontact_steps=int(no_contact.sum()),
        loaded_peak_N=peak(f[load,1]),loaded_tcp_peak_mm=peak(1000*f[load,2]),
        loaded_steps=int(load.sum()),loaded_station_peak_mm=peak(1000*f[load,4]),
        loaded_heading_peak_deg=peak(f[load,5]),band_median_N=band,
        trigger=r['detail'].get('band_trigger'),body_peak_m=peak(abs(l[:,0])),pitch_peak_rad=peak(abs(l[:,1])))


def compare(a,b,require_equal=False):
    n=min(len(a['applied']),len(b['applied']))
    m=min(len(a['signals']),len(b['signals']))
    diff={}
    for k,sl in [('base',slice(0,2)),('arm',slice(2,8)),('jaw',slice(8,9))]:
        diff[k]=first(a['applied'][:,sl],b['applied'][:,sl])
    for k,sl in [('leg',slice(46,58)),('wheel',slice(58,62))]:
        diff[k]=first(a['low'][:,sl],b['low'][:,sl])
    command=min([n]+[x for x in diff.values() if x is not None])
    diff['drive_2ms']=first(a['drive'],b['drive'])
    diff['state']=first(a['qpos'],b['qpos'])
    assert same(a['image_sha'],b['image_sha']) and same(a['exposure'],b['exposure'])
    for key in ('applied','sensor','control','qpos','qvel','signals','drive','wheel'):
        if key in ('signals','drive','wheel'): end=min(m,10*command)
        elif key in ('qpos','qvel'): end=command+1
        elif key=='sensor': end=min(n,command+1)
        else: end=command
        assert same(a[key][:end],b[key][:end]),(key,command)
    if diff['drive_2ms'] is not None:
        assert diff['drive_2ms']>=10*command
    if require_equal: assert command==n
    if command==n:
        assert len(a['signals'])==len(b['signals'])
        for key in ('low','aux'):
            if key=='low' or require_equal: assert same(a[key],b[key]),key
    return dict(first=diff,prefix_decisions=command,prefix_steps=min(m,command*10),
                changed=command<n,identical_physical_trace=command==n)


def checked_job(wave,key,index,level,task):
    spec=wave['tasks'][key]
    path=F/'jobs'/key
    meta=read(path/'native_plan.json')
    issued=read(path/'issued.json')
    assert issued['wave_sha']==DIGEST and issued['decision_sha']==wave['decision']
    assert issued['sources']==wave['sources'] and read(path/'spec.json')==spec
    assert meta['source']==spec['source']==dict(index=index,load=level)
    assert meta['load']==level and meta['friction']==LEVELS[level] and meta['damping']==.3
    assert meta['task']==task and meta['arm']=='reference' and meta['scale']==1.
    scene=meta['scene']
    assert scene['side']+str(scene['goal'])==task and scene['draw_index']==index
    assert scene['split']=='iros-01a26974-d005-native-dev'
    payload=json.dumps([scene['side'],scene['goal'],scene['perturbation']],sort_keys=True,separators=(',',':'))
    assert hashlib.sha256(payload.encode()).hexdigest()==meta['root']
    mode='fork' if key.startswith('audit_') else 'full'
    assert spec['mode']==mode and 'cutoff' not in spec
    result=read(path/'result.json')
    assert result['mode']==mode and result['source']==spec['source']
    assert len(result['rows'])==len(spec['candidates'])
    return meta,result


def candidate(spec,key,tag,task):
    cfg=next(x for x in spec['candidates'] if x['id']==tag)
    meta,row,a=load(key+':'+tag)
    assert row['cfg']=={k:v for k,v in cfg.items() if k!='id'}
    assert row['from_zero']==(spec['mode']=='full') and row['mode']==spec['mode']
    assert row['root']==meta['root'] and row['task']==task
    assert row['origin']+row['physics_steps']==row['steps']
    return grade(row,a,task),a


def summary(rows):
    def stats(side):
        data=[v[side] for v in rows]
        return {k:max((v[k] for v in data if v[k] is not None),default=None)
                for k in ('peak_N','noncontact_peak_N','pre_E4_peak_N','loaded_peak_N','loaded_tcp_peak_mm',
                          'initial_unsupported_steps','later_unsupported_steps','loaded_unsupported_steps',
                          'max_unsupported_streak','wheel_slip_violation_streak','early_ms')}
    return dict(pairs=len(rows),roots=len({v['root'] for v in rows}),
                control_E12=sum(v['control']['full'] for v in rows),
                forward_E12=sum(v['forward']['full'] for v in rows),
                gains=sum(v['forward']['full'] and not v['control']['full'] for v in rows),
                losses=sum(v['control']['full'] and not v['forward']['full'] for v in rows),
                new_adverse=sum(bool(set(v['forward']['violations'])-set(v['control']['violations'])) for v in rows),
                changed=sum(v['comparison']['changed'] for v in rows),
                early_control=sum(v['control']['early'] for v in rows),
                early_forward=sum(v['forward']['early'] for v in rows),
                new_early=sum(v['forward']['early'] and not v['control']['early'] for v in rows),
                later_support_lost_forward=sum(v['forward']['later_unsupported_steps']>0 for v in rows),
                later_support_lost_control=sum(v['control']['later_unsupported_steps']>0 for v in rows),
                maximum_forward=stats('forward'),maximum_control=stats('control'),
                first_failure_control=dict(Counter(x for v in rows for x in v['control']['violations'])),
                first_failure_forward=dict(Counter(x for v in rows for x in v['forward']['violations'])))


def group(rows,field):
    return {k:summary([v for v in rows if v[field]==k]) for k in sorted({r[field] for r in rows})}


def main():
    assert __debug__ and sha(PLAN)==DIGEST
    wave=read(PLAN)
    assert sha(F/'src/decision.json')==wave['decision']
    for name,digest in wave['sources'].items(): assert sha(F/'src'/name)==digest,name
    assert len(wave['tasks'])==36
    sealed={p.stem for p in (F/'receipts').glob('*.json')}
    roots={}
    pairs=[]
    screens=[]
    missing=[]
    bad=[]
    for index in range(8):
        task=TASKS[index%4]
        for level in LEVELS:
            key='new%02d_%s'%(index,level)
            audit='audit_'+key
            active=task.startswith('pull')
            branches=['clock','analytic']+(['arm','no_leg','no_wheel'] if level=='mid' else []) if active else []
            if key not in sealed:
                missing.append(key)
                missing.extend(audit+':'+x for x in branches)
                continue
            try:
                meta,r=checked_job(wave,key,index,level,task)
                assert meta['scene']==roots.setdefault(index,meta['scene'])
                info=dict(index=index,task=task,side=task[:-2],load=level,root=meta['root'])
                spec=wave['tasks'][key]
                control,a=candidate(spec,key,'K',task)
                forward,b=candidate(spec,key,'forward',task)
                cmp=compare(a,b,not active)
                if not active:
                    assert control['full']==forward['full'] and control['events']==forward['events']
                pairs.append(dict(info,key=key,control=control,forward=forward,comparison=cmp))
            except Exception as exc:
                bad.append(dict(key=key,reason=repr(exc),line=last_line(exc)))
                missing.extend(audit+':'+x for x in branches)
                continue
            if not branches: continue
            if audit not in sealed:
                missing.extend(audit+':'+x for x in branches)
                continue
            try:
                other,res=checked_job(wave,audit,index,level,task)
                assert other==meta and res['shared']['steps']==res['shared_steps']
                assert sha(F/'jobs'/audit/'prefix/state.pkl.zst')==res['shared']['state']
            except Exception as exc:
                bad.append(dict(key=audit,reason=repr(exc),line=last_line(exc)))
                missing.extend(audit+':'+x for x in branches)
                continue
            for tag in branches:
                try:
                    row,x=candidate(wave['tasks'][audit],audit,tag,task)
                    vsK=compare(a,x)
                    vsF=compare(x,b)
                    assert min(vsK['prefix_steps'],vsF['prefix_steps'])>=res['shared_steps']
                    screens.append(dict(info,key=audit,ablation=tag,control=row,forward=forward,
                                        comparison=vsF,vs_K=vsK,shared_steps=res['shared_steps']))
                except Exception as exc:
                    bad.append(dict(key=audit+':'+tag,reason=repr(exc),line=last_line(exc)))
    assert len({v['root'] for v in pairs})==len(roots) or bad
    complete=len(pairs)==24 and len(screens)==36 and not missing and not bad
    report=dict(plan_sha=DIGEST,verified_complete=complete,
        physical_steps_added=0,training_updates=0,
        expected=dict(full_pairs=24,unique_roots=8,forked_controls=36),
        missing=missing,invalid=bad,primary=summary(pairs),by_task=group(pairs,'task'),
        by_side=group(pairs,'side'),by_load=group(pairs,'load'),by_index=group(pairs,'index'),
        ablation_vs_forward=group(screens,'ablation'),
        ablation_by_load={tag:group([r for r in screens if r['ablation']==tag],'load')
                          for tag in sorted({r['ablation'] for r in screens})},
        primary_rows=pairs,screening_rows=screens,
        definitions=dict(noncontact='2 ms interval with sum of door-contact force norms <=0.01 N',
            loaded='native open or hold phase. pre_E4 includes the grasp.',
            frames='Actual 10 Hz RGBD up to permit. Clock timestamps only after permit.',
            control='K in primary pairs. Named forked ablation in screening rows. Forward always full from frame zero.',
            limitations='Rechecked trace values, event sequence and logged dwell conditions. Native-only predicates such as substep yaw rate, stow and unexpected contact labels rely on the hash-checked native receipt.'))
    print(json.dumps(report,allow_nan=False))
    if bad or ('--complete' in sys.argv and not complete): sys.exit(1)


def last_line(exc):
    t=exc.__traceback__
    while t.tb_next: t=t.tb_next
    return [t.tb_frame.f_code.co_name,t.tb_lineno]


if __name__=='__main__':
    main()
