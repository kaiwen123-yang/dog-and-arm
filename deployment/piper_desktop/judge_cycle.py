"""Score two operations on one uninterrupted fixed-Piper physics clock."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import judge_close, judge_open
from .history import DeskHistory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def check_streams(run, sim, physics, traj, commands):
    t, q, v = (traj[n] for n in ('time_s','qpos','qvel'))
    n = len(commands['target7'])
    x = physics
    period = sim['policy_period_s']
    dt = float(x['dt_s'])
    require(sim['direction']=='open_close' and sim.get('termination') is None,'Expected uninterrupted two-operation run')
    require(sim['phase_rate']==1. and sim.get('target_deg')==[60,0],
            'Expected the registered full-speed 60-degree opening and return to zero')
    require(n==sim['decision_count']==sim['planned_decisions'] and q.shape==v.shape==(n+1,9),
            'Incomplete global decision-state series')
    require(commands['target7'].shape==(n,7) and commands['raw23'].shape==commands['clipped23'].shape==(n,23),
            'Incomplete command history')
    require(abs(dt-.002)<1e-12 and abs(period-.020)<1e-12, 'Decision or physics clock differs from registration')
    require(len(t)==n+1 and len(x['time_s'])==10*n and len(commands['time_s'])==n, 'Global clock length mismatch')
    for clock, step in ((t,period),(commands['time_s'],period),(x['time_s'],dt)):
        require(np.allclose(clock, np.arange(len(clock))*step, rtol=0,atol=1e-8), 'Nonuniform, reset or duplicated clock')
    require(abs(t[-1]-sim['integrated_s'])<1e-8 and np.array_equal(commands['time_s'],t[:-1]), 'Clock endpoints disagree')
    # Independent loggers: trajectory state at each policy call versus the starting state
    # captured at the corresponding solved substep in the 500 Hz physical trace.
    require(np.array_equal(q[:-1,1:7],x['arm_q_rad'][::10]) and np.array_equal(v[:-1,1:7],x['arm_qvel_rad_s'][::10]),
            'Arm positions or angular rates do not match physics at the decision boundaries')
    require(np.array_equal(np.rad2deg(q[:-1,0]),x['hinge_deg'][::10]) and np.array_equal(v[:-1,0],x['hinge_velocity_rad_s'][::10]),
            'Hinge states do not match the solved decision boundaries')
    require(np.array_equal(q[:-1,7]-q[:-1,8],x['width_m'][::10]), 'Jaw feedback does not match the solved physics')
    require(np.isfinite(q).all() and np.isfinite(v).all() and all(np.isfinite(commands[k]).all() for k in ('raw23','clipped23','target7')),
            'Nonfinite command or decision state')
    require(np.array_equal(np.clip(commands['raw23'],-1.,1.),commands['clipped23']), 'Raw and clipped command logs disagree')
    if (run/'terminal.npz').is_file():
        last = arrays(run/'terminal.npz')
        require(np.array_equal(last['qpos'],q[-1]) and np.array_equal(last['qvel'],v[-1]), 'Final snapshot differs from trajectory')
    return dict(physics_steps=10*n,decision_count=n,decision_states=n+1,elapsed_s=float(t[-1]),
                coordinate_agreement_at_all_decisions=True, uniform_2ms_and_20ms_clocks=True)


def check_transition(run, sim, traj, commands, manifest, quaternion):
    tr = json.loads((run/'transition.json').read_text())
    checkpoint = sim['transition_decision']
    require(checkpoint==tr['decision'] and 10<=checkpoint<len(commands['target7']), 'Invalid operation boundary')
    require(abs(tr['time_s']-traj['time_s'][checkpoint])<1e-8, 'Transition occurs off the state clock')
    before,after=tr['before'],tr['after']
    keys=('integration_sha256','qpos_sha256','qvel_sha256','history_sha256','previous_sha256','last_target_sha256','qfrc_bias_sha256')
    for k in keys:
        require(isinstance(before[k],str) and len(before[k])==64 and before[k]==after[k], f'{k} changed across reference switch')
    state=arrays(run/'transition.npz')
    a,b=state['integration_before'], state['integration_after']
    require(a.ndim==1 and a.size>=19 and np.isfinite(a).all(), 'Invalid saved MuJoCo integration state')
    require(array_sha(a)==array_sha(b)==before['integration_sha256'], 'Saved integration states differ from each other or hash')
    # mjSTATE_INTEGRATION starts with time, qpos (9), qvel (9) for this model.
    q,v = traj['qpos'],traj['qvel']
    require(abs(a[0]-traj['time_s'][checkpoint])<1e-10 and np.array_equal(a[1:10],q[checkpoint])
            and np.array_equal(a[10:19],v[checkpoint]), 'MuJoCo integration vector does not match logged boundary')
    require(array_sha(q[checkpoint])==before['qpos_sha256'] and array_sha(v[checkpoint])==before['qvel_sha256'],
            'Boundary qpos or qvel hash mismatch')
    targets=commands['target7']
    require(array_sha(targets[checkpoint-1])==before['last_target_sha256'],'Boundary retained physical command differs from preceding actual target')
    h=DeskHistory(manifest,quaternion)
    def append(i):
        return h.update(q[i,1:7],q[i,7]-q[i,8],v[i,1:7],v[i,7]-v[i,8])
    for i in range(checkpoint-10,checkpoint):
        h.applied_target(targets[i-1])
        append(i)
    h.applied_target(targets[checkpoint-1])
    require(array_sha(h.rows)==before['history_sha256'] and array_sha(h.previous)==before['previous_sha256'],
            'History or actually applied previous command cannot be reconstructed from preceding ten decisions')
    previous_rows=h.rows.copy()
    first=append(checkpoint)
    require(array_sha(first)==tr['first_close_history_sha256'] and np.array_equal(first[:9],previous_rows[1:])
            and np.array_equal(first[-1,-23:],h.previous), 'First close observation did not advance the carried history by exactly one real frame')
    return dict(decision=checkpoint,physics_step=checkpoint*10,time_s=float(traj['time_s'][checkpoint]),
                integration_state_elements=int(a.size),equal_before_after=list(keys),
                confirmed_with_global_arrays=['integration_sha256','qpos_sha256','qvel_sha256','history_sha256','previous_sha256','last_target_sha256','first_close_history_sha256'],
                overlapping_history_rows=9,closing_first_previous_command_matches_last_opening_target=True,
                qpos=q[checkpoint].tolist(),qvel=v[checkpoint].tolist(),
                transition_json_sha256=sha(run/'transition.json'),transition_npz_sha256=sha(run/'transition.npz'))


def sliced(physics, start, end):
    n=len(physics['time_s'])
    segment={k:(x[start:end] if x.ndim and len(x)==n else x) for k,x in physics.items()}
    segment['time_s']=segment['time_s']-segment['time_s'][0]
    return segment


def absolute_event(event, operation, offset, dt):
    e=dict(event,operation=operation,relative_first_step=event['first_step'],
           relative_end_step_exclusive=event['end_step_exclusive'],relative_end_time_s=event['end_time_s'])
    e['first_step']+=offset
    e['end_step_exclusive']+=offset
    e['start_time_s']=e['first_step']*dt
    e['end_time_s']=e['end_step_exclusive']*dt
    return e


def joint_failure(phase, offset, dt, error):
    if error is None:
        return None
    absolute=dict(error,operation=phase,relative_step=error['step'],relative_time_s=error['time_s'])
    absolute['step']+=offset
    absolute['time_s']=absolute['step']*dt
    return absolute


def independent_windows(physics, cfg, operation, begin, end, events):
    """Reconstruct first exact dwell windows from Boolean runs (independent of scorer iteration)."""
    s=slice(begin,end)
    theta,omega,width,dist=(physics[k][s] for k in ('hinge_deg','hinge_velocity_rad_s','width_m','tcp_handle_m'))
    both=(physics['finger_normal_n'][s]>cfg['contact_n']).all(axis=1)
    detached=physics['door_force_sum_n'][s]<=cfg['contact_n']
    near=dist<=cfg['tcp_tol_m']
    clear=dist>=cfg['retreat_min_m']
    quiet=abs(omega)<cfg['door_quiet_rad_s']
    at_goal=abs(theta-cfg['target_deg'])<=cfg['angle_tol_deg']
    at_start=abs(theta-cfg.get('initial_angle_deg',cfg['closed_deg']))<=cfg['angle_tol_deg']
    gripped=near&both&(width>=cfg['grasp_width_min_m'])&(width<=cfg['grasp_width_max_m'])
    home=np.max(abs(physics['arm_q_rad'][s]-physics['arm_home_rad']),axis=1)<cfg['stow_error_rad']
    stopped=np.max(abs(physics['arm_qvel_rad_s'][s]),axis=1)<cfg['stow_speed_rad_s']
    final=at_goal&quiet&detached&clear&home&stopped
    conditions={'reach_handle':near,'grasp':gripped&at_start,operation:at_goal&both,'hold':at_goal&gripped&quiet,
                'release':detached&(width>=cfg['release_min_m']),'retreat_arm':detached&clear,
                'post_release_hold':detached&clear&quiet&at_goal,'stow':detached&home,'final':final}
    prior=0
    windows={}
    for (phase,seconds),event in zip(cfg['dwell_s'].items(),events,strict=True):
        mask=conditions[phase][prior:]
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
        lengths=edges[1::2]-edges[::2]
        dwell=round(seconds/cfg['dt_s'])
        feasible=np.flatnonzero(lengths>=dwell)
        require(len(feasible)>0,f'Independent {operation}/{phase} dwell missing')
        first=prior+int(edges[2*feasible[0]])
        prior=first+dwell
        require(event['phase']==phase and event['first_step']==begin+first and event['end_step_exclusive']==begin+prior,
                f'Independent dwell differs from judge at {operation}/{phase}')
        windows[phase]={'start_s':(begin+first)*cfg['dt_s'],'end_s':(begin+prior)*cfg['dt_s'],'dwell_s':seconds}
    return windows


def evaluate(run, manifest_file, reference):
    sim=json.loads((run/'simulation.json').read_text())
    manifest=json.loads(manifest_file.read_text())
    require(sim['source_policy_manifest_sha256']==sha(manifest_file), 'Policy manifest mismatch')
    require(sim['reference_sha256']==sha(reference), 'Opening reference mismatch')
    with np.load(reference,allow_pickle=False) as ref:
        quaternion=ref['qpos'][0,3:7]
        require(sim['transition_decision']==len(ref['qpos'])-1,'Transition does not end the registered opening reference')
    physics,traj,commands=(arrays(run/f'{n}.npz') for n in ('physics','trajectory','commands'))
    stream=check_streams(run,sim,physics,traj,commands)
    switch=check_transition(run,sim,traj,commands,manifest,quaternion)
    dt=float(physics['dt_s'])
    split=switch['physics_step']
    parts={'open':(0,split,judge_open),'close':(split,len(physics['time_s']),judge_close)}
    results,events,windows={},[],{}
    fail=None
    for operation,(start,end,scorer) in parts.items():
        section=sliced(physics,start,end)
        result=scorer.score(section,phase_rate=1.)
        absolute=[absolute_event(e,operation,start,dt) for e in result['events']]
        events.extend(absolute)
        results[operation]=dict(result,global_start_step=start,global_end_step_exclusive=end,global_start_time_s=start*dt)
        if not result['success'] and fail is None:
            fail=joint_failure(operation,start,dt,result['failure'])
        if result['success']:
            cfg=json.loads(scorer.RULES.read_text())
            windows[operation]=independent_windows(physics,cfg,operation,start,end,absolute)
    r=dict(operation='open_close',success=fail is None,failure=fail,trace_sha256=sha(run/'physics.npz'),
           events=events,segments=results,transition_decision=switch['decision'],transition_time_s=switch['time_s'],
           registered_physics_steps=stream['physics_steps'],scored_through_step=stream['physics_steps']-1,
           initial_hinge_deg=float(np.rad2deg(traj['qpos'][0,0])),switch_hinge_deg=float(np.rad2deg(traj['qpos'][switch['decision'],0])),
           final_angle_deg=float(np.rad2deg(traj['qpos'][-1,0])),real_door_force_n=None)
    audit=dict(domain='one continuously recorded fixed-arm simulation',success=r['success'],stream=stream,transition=switch,
               trace_sha256=r['trace_sha256'],trajectory_sha256=sha(run/'trajectory.npz'),commands_sha256=sha(run/'commands.npz'),
               physical_event_windows_absolute_s=windows)
    if r['success']:
        cfg=json.loads(judge_close.RULES.read_text())
        opened,closed=(results[p]['events'] for p in parts)
        release=next(e for e in opened if e['phase']=='release')['end_step_exclusive']
        grasp=split+next(e for e in closed if e['phase']=='grasp')['first_step']
        contact=physics['door_force_sum_n']>cfg['contact_n']
        new_contact=np.flatnonzero(contact[split:grasp+1])
        require(len(new_contact)>0,'Physical close regrasp has no new contact')
        first_touch=split+int(new_contact[0])
        require(not contact[release:first_touch].any(),'Door contact bridges the two operations')
        both=(physics['finger_normal_n']>cfg['contact_n']).all(axis=1)
        require(not both[split] and both[grasp], 'Missing distinct closing grasp')
        first_bilateral=split+int(np.flatnonzero(both[split:grasp+1])[0])
        audit['separation']=dict(opening_release_confirmed_s=release*dt,closing_first_new_door_contact_s=first_touch*dt,
                 continuously_detached_s=(first_touch-release)*dt,midpoint_tcp_clearance_m=float(physics['tcp_handle_m'][split]),
                 midpoint_arm_max_speed_rad_s=float(np.abs(physics['arm_qvel_rad_s'][split]).max()),
                 midpoint_arm_max_home_error_rad=float(np.abs(physics['arm_q_rad'][split]-physics['arm_home_rad']).max()),
                 first_closing_bilateral_s=first_bilateral*dt,first_closing_bilateral_deg=float(physics['hinge_deg'][first_bilateral]),
                 opening_verified_final_window=windows['open']['final'],close_verified_new_grasp_window=windows['close']['grasp'])
    return r,audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--reference',required=True,type=Path)
    a=parser.parse_args()
    try:
        result,verification=evaluate(a.run,a.manifest,a.reference)
    except (KeyError,ValueError,OSError,IndexError,TypeError) as exc:
        # Invalidate a previous judgement in this directory if the recorded inputs change.
        trace=a.run/'physics.npz'
        result=dict(operation='open_close',success=False,failure=dict(reason='invalid_recording',detail=str(exc)),
                    trace_sha256=sha(trace) if trace.is_file() else None,events=[],segments={})
        verification=dict(success=False,failure=result['failure'])
    for filename,value in [('judge.json',result),('independent_verification.json',verification)]:
        (a.run/filename).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:result.get(k) for k in ('operation','success','failure','transition_time_s','final_angle_deg')}))
    if not result['success']:
        raise SystemExit(1)
