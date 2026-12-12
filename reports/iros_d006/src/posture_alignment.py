"""D006 read-only alignment and stance audit, panels 18 and 19.

After the D006 environment, python -B "$G/src/posture_alignment.py" --panel all
No World, actor, optimizer, contact-solver step or mutable ledger. Prints JSON.
"""
import argparse
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from n6_check import G, load, read, sha
from posture_audit import single, state, compare, request
from scripts.mm10.learning10 import coefs

REMOVALS=('arm','no_leg','no_wheel','fixed','time','zeroD','tx9','conv','analytic','clock')
SUBPHASE=('no_pre_v','no_pre_pose','no_loaded_v','no_loaded_pose')
ODOM=coefs()
ARM_SCALE=.5*np.array([5.2359876,3.1415926,2.9670597,4.7123888,3.1241392,5.9341194])
FIELDS=('applied','low','drive','roll','sensor','control','wheel','qpos','qvel','signals','image_sha','exposure')


def smooth(x):
    y=np.clip(x,0.,1.)
    return y*y*y*(10.+y*(-15.+6.*y))


def first(x):
    i=np.flatnonzero(x)
    return int(i[0]) if len(i) else None


def top(x):
    return float(np.max(abs(x))) if np.size(x) else None


def streak(x):
    d=np.diff(np.r_[0,np.asarray(x,int),0])
    return int(np.max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),initial=0))


def axes(q):
    return Rotation.from_quat(np.roll(q[3:7],-1)).as_matrix()


def odometry(a,k):
    # Reconstruct the station estimate through the previous decision from the
    # last camera update. This projection never touches hidden scoring columns.
    p=a['sensor'][:k,:52]
    c=a['control'][:k]
    anchor=int(np.flatnonzero(c[:,5]>0)[-1])
    assert anchor<k-1 and c[anchor,7] and c[anchor,4]
    xy=c[anchor,8:10].copy()
    v=np.array([float(row[35:39]@ODOM) for row in p])
    w=np.array([float(row[49:52]@-row[46:49]) for row in p])
    error=0.
    for i in range(anchor+1,k):
        h=-.010*(w[i]+w[i-1])
        xy[0]-=.010*(v[i]+v[i-1])
        xy=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])@xy
        error=max(error,float(max(abs(xy-c[i,8:10]))))
    assert error<1.e-8
    return anchor,error


def causal(r,a):
    """Replay only from recorded actor-side signals. Force estimates are inputs
    to this audit. A separate estimator audit checks the sensor-to-force mapping.
    """
    cfg=r['cfg']; detail=r['detail']
    aux=a['aux']; c=a['control']; t=c[:,2]-detail['begin4']
    assert np.array_equal(t,aux[:,0]) and aux.shape[1] in (44,48)
    assert not any(cfg.get(k,0.) for k in ('new_z','new_pitch','new_roll'))
    loc=np.flatnonzero(t==-119)
    assert len(loc)==1
    k=int(loc[0])
    anchor,err=odometry(a,k)
    e0=float(c[k-1,8])
    end=cfg.get('pre_end',-48)
    stop=int(np.flatnonzero(t==end)[0])
    assert not c[k:stop+1,6].any()
    amp=float(smooth((e0-cfg.get('dead',.00045))/.0021))
    curve=amp*smooth((t+118)/18)*smooth((end-t)/18)
    pre=curve[:,None]*np.asarray([cfg.get('pre_v',0.),0.,cfg.get('pre_z',0.),cfg.get('pre_pitch',0.),0.])
    if aux.shape[1]==48:
        assert e0==detail['pre_x'] and abs(amp-detail['trim'])<1.e-12
        assert np.allclose(aux[:,-4],amp*(np.arange(len(t))>=k),atol=1.e-12,rtol=0.)
        assert np.allclose(aux[:,-3:],pre[:,[0,2,3]],atol=1.e-12,rtol=0.)
    else:
        assert not pre.any()
    span=detail['begin6']-detail['begin4']
    use=(t>=-104)&(t<span+45)&(c[:,6]==0)
    f=np.zeros(len(t));gate=f.copy();peak=0.;current=0.;level=0.
    # Clock, analytical and learned inputs enter the very same rate limiter.
    for i in np.flatnonzero(use):
        current+=.33*(aux[i,4]-current)
        f[i]=current
        if t[i]>=cfg.get('detect',18):
            peak=max(peak,current)
            value=peak if cfg.get('latch',True) else current
            target=smooth((value-cfg.get('lower',.65))/cfg.get('span',1.20))
            level+=np.clip(target-level,-.06,.06)
        gate[i]=level
    assert np.allclose(f[use],aux[use,5],atol=1.e-11,rtol=0.)
    assert np.allclose(gate[use],aux[use,6],atol=1.e-11,rtol=0.)
    pulse=gate*smooth((t-31)/40)*smooth((165-t)/44)
    shape=smooth((t-31)/55)*smooth((min(span-55,235)-t)/55)
    envelope=shape if cfg.get('scheduled_pose') else gate*shape
    if cfg.get('posture')=='none':
        envelope=np.zeros_like(t)
    # Clip the desired change in actual decision time, including skips of
    # the nominal opening clock. The trim signal is added after the limiter.
    pose=envelope[:,None]*np.asarray([cfg['height'],cfg['pitch']])
    limit=cfg['smooth']
    for i in range(1,len(pose)):
        pose[i]=np.clip(pose[i],pose[i-1]-limit,pose[i-1]+limit)
    expected=pre.copy()
    expected[:,:2]+=pulse[:,None]*np.asarray([cfg['vx'],cfg['wz']])
    expected[:,2:4]+=pose
    take=(t>=-119)&(t<span+44)
    actual=request(a)
    assert np.array_equal(actual[take,:2].astype('f'),expected[take,:2].astype('f'))
    assert np.allclose(actual[take,2:],expected[take,2:],atol=1.e-12,rtol=0.)
    return dict(sample_tick=k,source_tick=k-1,source_e0_mm=e0*1000,
                last_measurement_tick=anchor,odometry_max_abs_m=err,
                score_only_previous_true_forward_mm=1000*float(c[k-1,15]),
                possible_trim_fraction=amp,pre_end_tick=stop,pre_end_relative=end,
                first_trim_command=first(np.any(pre!=0.,axis=1)),
                nonzero_trim_ticks=int(np.any(pre!=0.,axis=1).sum()),
                scheduled_pose=bool(cfg.get('scheduled_pose')),
                reconstructed_ticks=int(take.sum()),max_pose_error=top(actual[take,2:]-expected[take,2:]),
                first_loaded_posture_tick=first(np.any(pose!=0.,axis=1)),
                gate_first_tick=first(gate>0),gate_peak=float(gate.max()),
                scheduled_request_integral_mm=float(np.sum(pre[:,0])*.02*1.e3))


def pregrasp(r,x,info):
    a,b=info['sample_tick'],info['pre_end_tick']
    q=x['qpos'];c=x['control'];g=x['signals'];w=x['wheel'];v=x['qvel']
    p=request(x);y=state(x)
    contact=first(g[:,18]>.01)
    assert contact is not None and contact>=10*b
    # True contacts need not coincide with the onset of E4 in the judge.
    first_closing=first((np.arange(len(p))>=a)&(x['applied'][:,8]<x['applied'][a,8]-1.e-6))
    win=slice(a,b)
    h=slice(10*a,10*b)
    travel=(axes(q[a]).T@(q[b,:3]-q[a,:3]))*1000.
    end_contact=contact//10
    wheels=x['low'][win,58:62]*6.
    actual=v[a:b,9:22:4]
    assert np.allclose(wheels,x['drive'][h][::10,12:16],atol=1.e-6,rtol=0.)
    slip=np.hypot(w[h,4:8],w[h,8:12])
    assert np.isfinite(slip).all() and not np.any(g[h,18]>.01)
    events=r['event_log']
    return dict(first_contact_step=contact+1,window_to_first_contact_ms=2*(contact-10*b),
                jaw_close_tick=first_closing,judge_grasp_start_step=events[2]['end_step']+1,
                contact_free=True,before_jaw_motion=bool(first_closing is None or b<=first_closing),
                body_translation_mm=travel.tolist(),planar_mm=float(np.linalg.norm(q[b,:2]-q[a,:2])*1000),
                station_error_mm=[float(g[i,4]*1000.) for i in (a*10,b*10,contact)],
                station_peak_mm=top(g[h,4])*1000.,heading_peak_deg=top(g[h,5]),
                height_pitch_roll_change_peak=(np.max(abs(y[a:b+1,2:]-y[a,2:]),axis=0)*1000).tolist(),
                forward_residual_mm=(c[[a-1,b-1,end_contact-1],8]*1000.).tolist(),
                true_forward_residual_mm=(c[[a-1,b-1,end_contact-1],15]*1000.).tolist(),
                command_peak=(np.max(abs(p[win]),axis=0)*1000.).tolist(),
                target_wheel_peak_rad_s=top(wheels),measured_wheel_peak_rad_s=top(actual),
                slip_peak_m_s=top(slip),unsupported_steps=int((~w[h,12:16].all(1)).sum()),
                at_first_contact_tcp_mm=float(g[contact,2]*1000.))


def kinematics(r,x):
    # Solver rejects are accounted from the runner's counters. Independently
    # measure the actual reference, drive and encoder increments at re-entry.
    detail=r['detail'];s=r['sw']
    c=x['control'];drive=x['drive'];g=x['signals'];q=x['sensor'][:,16:22]
    angles=x['applied'][:,2:8].astype(float)*ARM_SCALE
    n=len(angles)
    skips=[]
    for t,count,raw in detail['transitions']:
        assert 0<t-count<t<n
        skips.append(dict(first_tick=t-count,reentry_tick=t,count=count,
                          raw_ik_offset_gap_rad=raw,reference_increment_rad=top(angles[t]-angles[t-1]),
                          encoder_increment_rad=top(q[t]-q[t-1]),
                          first_drive_increment_rad=top(drive[t*10,16:22]-drive[t*10-1,16:22]),
                          peak_force_next_100ms_N=top(g[t*10:t*10+50,1])))
    recovered=sum(item['count'] for item in skips)
    assert recovered<=r['ikfail'] and r['ikfail']==detail['skip']
    assert detail['longest']==max([r['ikfail']-recovered]+[s['count'] for s in skips])
    window=(c[:,3]>=2)&(c[:,3]<=5)
    ix=np.flatnonzero(window[1:]&window[:-1])+1
    joint_inc=np.max(abs(angles[ix]-angles[ix-1]),axis=1)
    jump=np.flatnonzero((np.diff(c[:,2])>1)&(np.arange(n-1)>=s))+1
    clock=[]
    for t in jump:
        if c[t,3]>6:
            continue
        clock.append(dict(tick=int(t),nominal_index_change=int(c[t,2]-c[t-1,2]),
                          leg_target_increment_rad=top(x['low'][t,2:14]-x['low'][t-1,2:14]),
                          leg_drive_increment_rad=top(drive[t*10,:12]-drive[t*10-1,:12]),
                          arm_target_increment_rad=top(angles[t]-angles[t-1]),
                          peak_force_next_100ms_N=top(g[t*10:t*10+50,1])))
    return dict(rejected=r['ikfail'],recovered=recovered,longest=detail['longest'],reentries=skips,
                held_correction_ticks=detail['catch_count'],max_ik_trial_error_m=detail['max_err'],
                max_ik_trial_rotation_rad=detail['peak_trial_rot'],nominal_jumps=clock,
                arm_target_peak_increment_rad=float(joint_inc.max()),arm_encoder_peak_increment_rad=top(q[ix]-q[ix-1]),
                arm_target_increments_over_028=int((joint_inc>.028+1.e-6).sum()))


def inspect(label,m,r,x):
    assert r['from_zero'] and not r['origin'] and not r['truncated']
    summary=single(label,m,r,x)
    info=causal(r,x)
    phase=pregrasp(r,x,info)
    kin=kinematics(r,x)
    s=x['signals'];w=x['wheel'];a=x['aux']
    mask=np.isin(s[:,0],[3,4,5,6])
    first_support=first(w[:,12:16].all(1))
    slip=np.hypot(w[mask,4:8],w[mask,8:12])
    assert np.isfinite(slip).all()
    assert np.allclose(a[1:,0],x['control'][1:,2]-r['detail']['begin4'])
    gate=r['entry']['tick']
    finish=r['event_log'][1]['end_step']
    assert (gate*10<finish)==r['early']
    summary.update(entry_tick=gate,E2_step=finish,permit_after_E2_ms=int((10*gate-finish)*2),
                   clean_full=bool(r['full'] and not r['early']),violations=r['violations'],causal=info,
                   pregrasp=phase,ik=kin,first_support_step=first_support+1,
                   later_unsupported_steps=int((~w[first_support:,12:16].all(1)).sum()),
                   grip_slip_streak_steps=streak(np.any(slip>.025,axis=1)),
                   max_angle_deg=float(s[:,3].max()),force_peak_N=top(s[:,1]),
                   axial_observer=r['detail']['axial_observer'],reaction_observer=r['cfg']['sense'],
                   axial_proxy_max_mm=top(a[:,27]),axial_schedule_max_mm=top(a[:,28]),
                   axial_first_activation=first(a[:,29]>0),trace_ticks=len(x['applied']))
    return summary


def label(name):
    s=read(G/'jobs'/name/'spec.json')
    assert s['mode']=='full' and len(s['candidates'])==1
    return name+':'+s['candidates'][0]['id']


@lru_cache(maxsize=3)
def verified(name):
    return load(label(name))


def pair(base,other):
    m,r,x=verified(base);n,t,y=verified(other)
    stats=compare((m,r,x),(n,t,y))
    size=min(len(x['applied']),len(y['applied']))
    pre=x['aux'][:,0]
    a=int(np.flatnonzero(pre==-119)[0])
    b=int(np.flatnonzero(pre==-30)[0])
    first_drive=stats['first_drive_diff_step']
    if first_drive is not None:
        assert np.array_equal(x['signals'][:first_drive],y['signals'][:first_drive])
        assert np.array_equal(x['qpos'][:first_drive//10+1],y['qpos'][:first_drive//10+1])
    actual=np.vstack([x['qpos'][b,:3]-x['qpos'][a,:3],y['qpos'][b,:3]-y['qpos'][a,:3]])
    delta=axes(x['qpos'][a]).T@(actual[0]-actual[1])
    def difference(key,left,right):
        return first(np.any(x[key][:size,left:right]!=y[key][:size,left:right],axis=1))
    identical=all(np.array_equal(x[k],y[k],equal_nan=True) if k!='image_sha' else
                  np.array_equal(x[k],y[k]) for k in FIELDS)
    return dict(primary=base,comparator=other,full=[r['full'],t['full']],event_counts=[r['events'],t['events']],
                full_gain=int(r['full'])-int(t['full']),physical_equal=identical,
                first_wheel_target_diff_tick=difference('low',42,46),
                first_leg_target_diff_tick=difference('low',30,42),
                first_arm_jaw_diff_tick=difference('applied',2,9),
                equal_inputs_before_trim=bool(np.array_equal(x['sensor'][:a+1],y['sensor'][:a+1])),
                measured_trim_difference_mm=(1000*delta).tolist(),
                IK_rejection_delta=r['ikfail']-t['ikfail'],
                config_differences={k:[r['cfg'].get(k),t['cfg'].get(k)]
                     for k in sorted(set(r['cfg'])|set(t['cfg'])) if r['cfg'].get(k)!=t['cfg'].get(k)},**stats)


def plan(panel):
    pairs=[]
    for i in range(3,9):
        key=f'{i:02}'
        if panel in ('all','aligned'):
            pairs.append(('aligned'+key,'gated'+key))
        if panel in ('all','pitch'):
            pairs.extend([('pitch'+key,'gated'+key),('pitch'+key,'aligned'+key)])
    if panel in ('all','aligned'):
        pairs.extend(('aligned06','remove06_'+x) for x in REMOVALS)
        pairs.append(('gated06','remove06_no_wheel'))
    if panel in ('all','pitch'):
        pairs.extend((f'pitch{i:02}',f'cause{i:02}_'+x) for i in (3,6)
                     for x in (REMOVALS+SUBPHASE if i==6 else REMOVALS))
        pairs.extend([('cause06_no_pre_pose','gated06'),('cause06_no_pre_v','gated06'),
                      ('cause06_no_pre_pose','aligned06')])
    return pairs


def audit(panel):
    matches=plan(panel)
    names=sorted(set(k for ab in matches for k in ab))
    missing=[k for k in names if not (G/'receipts'/(k+'.json')).exists()]
    rows={};pairs=[]
    for a,b in matches:
        for k in (a,b):
            if k not in rows and k not in missing:
                rows[k]=inspect(label(k),*verified(k))
        if a in rows and b in rows:
            pairs.append(pair(a,b))
    panels={}
    for p in ('aligned','gated','pitch'):
        group=[rows[f'{p}{i:02}'] for i in range(3,9) if f'{p}{i:02}' in rows]
        if group:
            panels[p]=dict(completed=len(group),roots=len({x['root'] for x in group}),
                           E12=sum(x['full'] for x in group),clean=sum(x['clean_full'] for x in group),
                           early=sum(x['early'] for x in group),IK_rejections=sum(x['ik_rejects'] for x in group))
    return dict(panel=panel,verified_complete=not missing,missing=missing,expected=len(names),checked=len(rows),
                physical_roots=len({x['root'] for x in rows.values()}),panels=panels,
                cases=rows,pairs=pairs,read_only=True,physics_steps=0,training_updates=0,
                script_sha=sha(Path(__file__)),
                notes=['Same-root and same-plant comparisons, primary minus comparator. Each is a recorded full start.',
                       'Physical equality ignores diagnostics. The recorded previous estimate drives trim. The true residual is reported only for comparison. Jaw closure may begin while the trim is still active.',
                       'Same-clock trim displacement comparison uses [-119,-30] on all pairs. Per-case measurements stop at the configured end, or -48 for gated.',
                       'Onboard tangential projections are inputs to the causal replay, not ground truth. IK rejects use sealed solver counters, transitions and independent jump measurements.',
                       'Coordinates of displacement are forward, left, up. Pose and velocity order is vx, yaw rate, height, pitch, roll, in SI unless explicitly scaled. TCP order is tangential, radial, vertical.',
                       'The convention for time zero is the beginning of the template opening phase. First contact is the first solved interval with summed contact force above 0.01 N.',
                       'Comparisons cover two previously inspected physical roots. A compound ablation alone cannot attribute gain to any one phase.'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',choices=('all','aligned','pitch'),default='all')
    ap.add_argument('--compact',action='store_true')
    ap.add_argument('--complete',action='store_true')
    args=ap.parse_args()
    result=audit(args.panel)
    if args.compact:
        result['cases']={k:[v['events'],v['violations'],v['ik_rejects']] for k,v in result['cases'].items()}
        result['pairs']=len(result['pairs'])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if args.complete and not result['verified_complete']:
        raise SystemExit(1)
