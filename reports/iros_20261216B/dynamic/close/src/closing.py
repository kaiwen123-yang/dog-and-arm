"""Measured free-body door return, active / stationary / release-only comparison.
Each suffix starts at the exact last loaded integration state of one prefix.
No generator changes to qpos, door torque, door limits or gravity.
"""
from opening import *
from p6_base import signed_angle,wheel_rates,wheel_geometry
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor,as_completed
import math

DT=.002
PHASES=['close','hold','release','retreat_arm','post_release_hold','stow','retreat_base','final']
COLS='phase angle_deg speed_deg_s gap_mm force_N f1_N f2_N force_sum_N width_mm tilt_deg drift_mm heading_deg slip_m_s min_wheel_N margin_rad sat_ratio hinge_contact_Nm angle_request_deg base_reference_mm body_mm tracking_mm v_m_s yaw_rate_deg_s max_home_rad'.split()
def ramp(x):
    x=max(0.,min(1.,x))
    return x*x*x*(10-15*x+6*x*x)
def reset(instance,record):
    for k,v in record.items():
        setattr(instance,k,np.array(v) if isinstance(v,list) else v)

class ReturnArm(NativeArm):
    '''Blend out any steady offset of the previous controller from its exact final command.'''
    age=0.
    correction=np.zeros(3)
    def _tool_pose(self,d,a,*args,**kwargs):
        p,R=super()._tool_pose(d,a,*args,**kwargs)
        blend=1.-ramp(self.age/1.20)
        if blend>0:
            p+=blend*self.seed_delta
            R=Rotation.from_rotvec(blend*self.rot_delta).as_matrix()@R
        return p+self.correction,R

def restore(prefix):
    assert prefix['ready']
    a=prefix['entry']
    cfg,m=build(a['c'],a['goal'])
    path=OUT/prefix['array']
    assert sha(path.read_bytes())==prefix['array_sha']
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id)
    mj.mj_forward(m,d)
    arm=ReturnArm(m,d,cfg)
    drive=p6.BaseDrive(m,d,cfg)
    with np.load(path,allow_pickle=False) as z:
        mj.mj_setState(m,d,z['integration'],mj.mjtState.mjSTATE_INTEGRATION)
        d.qfrc_bias[:]=z['bias']
        gain=z['body_map']
    reset(arm,prefix['arm'])
    reset(drive,prefix['drive'])
    cfg['closed_command_width_m']=prefix['closed_width']
    mj.mj_kinematics(m,d)
    assert sha(state(m,d).tobytes())==prefix['integration_sha']
    assert abs(np.rad2deg(d.qpos[-1])-prefix['angle_deg'])<1e-10
    q,R=NativeArm._tool_pose(arm,d,prefix['effective'])
    arm.seed_delta=arm.position-q
    arm.rot_delta=Rotation.from_matrix(arm.rotation@R.T).as_rotvec()
    meter=p6.ContactMeter(m,'preview_floor','front' if cfg['stage']=='mobile' else 'back',.01,1.)
    return m,d,arm,drive,cfg,gain,meter

def simulate(prefix,mode,opt):
    m,d,arm,drive,cfg,gain,meter=restore(prefix)
    free=mode=='free'
    moving=mode!='station' and not free
    front=cfg['stage']=='mobile'
    yaw=prefix['ref_yaw']; axis=np.array([math.cos(yaw),math.sin(yaw)])
    theta=prefix['effective']; initial=theta
    raw=prefix['raw']; step=0
    offset=prefix['reference_mm']*.001
    ref=offset
    ff=prefix['feed_v']
    lastv=prefix['motion_v']
    origin=d.qpos[:2].copy()
    qprev=arm.command.copy()
    arm_ids=np.r_[drive.arms,drive.grip]
    arm_dofs=m.jnt_dofadr[m.actuator_trnid[arm_ids,0]]
    biasgain=m.actuator_gainprm[arm_ids,0]
    sate=np.asarray(prefix['sat'])
    lost,sliding,unloaded=[prefix[k] for k in ('lost','sliding','unloaded')]
    trace=[];frames=[];events=[];reason=None
    phase_id=2 if free else 0
    start=ready=0
    stream=hashlib.sha256()
    cumul_work=0.
    close_end=None; detached_at=None; touches=0
    minmargin=1e3
    while phase_id<len(PHASES):
        phase=PHASES[phase_id]
        t=step*DT; elapsed=(step-start)*DT
        base_move=phase in ('retreat_base','final')
        target_yaw=prefix['parking_yaw'] if base_move else yaw
        target=np.asarray(prefix['parking']) if base_move else np.asarray(prefix['ref_xy'])+ref*axis
        s=drive.state(d)
        q0=d.qpos.copy()
        angle,rate=np.rad2deg([q0[-1],d.qvel[-1]])
        drift=np.linalg.norm(s['xy']-target)
        heading=abs(math.degrees(signed_angle(s['yaw']-target_yaw)))
        tilt=math.degrees(max(abs(s['roll']),abs(s['pitch'])))
        zone=drift<=cfg['position_tol_m'] and heading<=cfg['heading_tol_deg']
        width=(q0[29]-q0[30])*1000
        if phase=='close':
            speed=opt['speed']*min(1.,elapsed/1.5)
            raw=max(0.,raw-DT*speed)
            if not lost and not sliding and zone and not np.any(sate):
                requested=max(raw,angle-opt['lead'],theta-speed*DT,0.)
                theta=min(theta,requested)
        phase_arm='open' if phase=='close' else phase
        fraction=min(1.,elapsed/cfg['phase_ramp_s'].get(phase,1.))
        mj.mj_kinematics(m,d)
        arm.age=t
        if step==start or step%5==0:
            qa,qf=arm.update(d,phase_arm,fraction,raw,theta)
            change=(qa-qprev)/5
        qprev+=change
        d.ctrl[arm_ids]=np.r_[qprev,qf]+d.qfrc_bias[arm_dofs]/biasgain
        d.ctrl[drive.legs]=drive.leg_commands(d)
        ratio=ramp(theta/max(.1,initial)) if moving else 1.
        if not base_move:
            nextref=offset*ratio
            ff+=.04*((nextref-ref)/DT-ff)
            ref=nextref
            wanted=float(np.clip(ff+2.*(axis@(target-s['xy'])),-.012,.012))
            lastv+=max(-.00008,min(.00008,wanted-lastv))
            turn=float(np.clip(1.8*signed_angle(yaw-s['yaw'])-.25*s['yaw_rate'],-.035,.035))
            sign,y=wheel_geometry(d,drive.body,drive.wheel_joints)
            d.ctrl[drive.wheels]=wheel_rates(sign,y,drive.radius,lastv,turn)
            if moving:
                d.ctrl[drive.legs]+=gain@np.array([.002,math.radians(.15),0.])*(4*ratio*(1-ratio))
        else:
            d.ctrl[drive.wheels]=drive.wheel_commands(d,target,target_yaw,'retreat' if phase=='retreat_base' else 'hold')
        assert d.qfrc_applied[-1]==0 and not np.any(d.xfrc_applied)
        stream.update(q0.tobytes());stream.update(d.qvel.tobytes());stream.update(d.ctrl.tobytes())
        mj.mj_step(m,d)
        c=meter.measure(d)
        gap=1000*np.linalg.norm(d.site_xpos[arm.grasp_id]-d.site_xpos[arm.handle_id])
        tracking=1000*np.linalg.norm(d.site_xpos[arm.grasp_id]-arm.position)
        net=np.linalg.norm(c.door_force)
        clear=c.force_norm_sum<=.01
        if phase_id>=3 and not clear:touches+=1
        slip=np.max(np.hypot(np.nan_to_num(c.slip_long),np.nan_to_num(c.slip_lat)))
        armq=d.qpos[arm.ik.q]
        margin=np.min(np.minimum(armq-arm.ik.bounds[:,0],arm.ik.bounds[:,1]-armq))
        minmargin=min(minmargin,margin)
        effort=np.abs(d.actuator_force)/m.actuator_forcerange[:,1]
        sate=np.where(effort>=.98,sate+DT,0.)
        unloaded=0. if c.supported.all() else unloaded+DT
        lost=lost+DT if phase_id<2 and not c.both else 0.
        sliding=sliding+DT if phase_id<=2 and slip>.025 else 0.
        stable=zone and s['speed']<.005 and abs(np.rad2deg(s['yaw_rate']))<.5 and c.supported.all()
        home=float(np.max(abs(q0[arm.ik.q]-arm.home)))
        # c.door_torque is on the robot about its base. Translate and reverse to the door hinge.
        dx,dy=(d.xpos[drive.body]-d.xanchor[arm.hinge])[:2]
        hinge_contact=-(c.door_torque[2]+dx*c.door_force[1]-dy*c.door_force[0])
        if phase_id==0:cumul_work+=hinge_contact*(d.qpos[-1]-q0[-1])
        trace.append([phase_id,angle,rate,gap,net,*c.finger_normal,c.force_norm_sum,width,tilt,
                      drift*1000,heading,slip,np.min(c.normal),margin,np.max(effort),hinge_contact,
                      theta,ref*1000,1000*(s['xy']-origin)@axis,tracking,s['speed'],np.rad2deg(s['yaw_rate']),home])
        if step%10==0:frames.append(np.concatenate(([step,phase_id],q0,d.ctrl,c.normal)))
        step+=1
        if not np.isfinite(d.qpos).all() or any(d.warning.number):reason='solver'
        elif margin<0:reason='arm_joint_limit'
        elif c.unexpected:reason='contact:'+','.join(sorted(c.unexpected))
        elif unloaded>=.1 or tilt>=5:reason='support_or_tilt'
        elif np.max(sate)>=.25:reason='saturation'
        elif lost>=.15:reason='lost_grip'
        elif sliding>=.2:reason='wheel_slip'
        elif not base_move and not zone:reason='operation_station'
        elif phase_id<2 and gap>5:reason='grip_gap'
        elif phase_id<2 and net>6:reason='loaded_force'
        elif phase_id>=3 and not clear:reason='recontact'
        elif not free and phase_id>=3 and abs(angle)>2:reason='reopened'
        if reason:break
        closed=abs(angle)<=2
        quiet=abs(rate)<np.degrees(.01)
        if phase_id==0:
            ok,dwell=closed and theta<=.05 and raw<=.000001 and c.both,75
        elif phase_id==1:
            ok,dwell=closed and quiet and c.both and stable and 12<=width<=35,250
        elif phase_id==2:
            ok,dwell=clear and width>=.9*cfg['open_width_m']*1000 and fraction>=1.,75
        elif phase_id==3:
            ok,dwell=clear and gap>=80 and tracking<=3 and fraction>=1. and arm.ik_position_error<=.002 and arm.ik_rotation_error<=.02,75
        elif phase_id==5:ok,dwell=clear and fraction>=1. and home<.025,75
        elif phase_id==6:ok,dwell=zone and drift<.010 and heading<1.,30
        else:
            ok,dwell=clear and stable and (free or (closed and quiet)) and (phase_id!=7 or home<.025),1500
        ready=ready+1 if ok else 0
        if ready>=dwell:
            events.append(dict(phase=phase,end=step,angle=angle,dwell=ready))
            if phase_id==0:close_end=step
            if phase_id==2:detached_at=step
            phase_id+=1
            start=step;ready=0
        elif elapsed>=(55. if phase=='close' else cfg['phase_timeout_s'][phase]):
            reason='timeout:'+phase;break
    x=np.asarray(trace,dtype='<f8')
    y=np.asarray(frames,dtype='<f4')
    assert x.shape==(step,len(COLS)) and np.isfinite(x).all()
    loaded=x[x[:,0]<2];closing=x[x[:,0]==0]
    both=(loaded[:,5:7]>.01).all(1)
    completed=not reason and phase_id==8
    result=dict(mode=mode,opt=opt,events=events,steps=step,reason=reason,last=phase,
           start_deg=prefix['angle_deg'],end_deg=np.rad2deg(d.qpos[-1]),min_deg=np.min(x[:,1]),
           peak_N=np.max(x[:,4]),min_margin_rad=minmargin,trigger_deg=angle,arm_joint_margin_covered=True,
           first_step_fingers=x[0,5:7],max_grip_mm=np.max(loaded[:,3]) if len(loaded) else None,
           peak_loaded_N=np.max(loaded[:,4]) if len(loaded) else None,
           open_to_close_prefix=prefix['prefix_sha'],integration_sha=prefix['integration_sha'],
           suffix_sha=stream.hexdigest(),ready_closed=bool(close_end),release_confirmed=bool(detached_at),
           loaded_n=len(loaded),both_n=int(sum(both)),missing_steps=np.flatnonzero(~both),
           contact_work_J=cumul_work,body_mm=closing[-1,19] if len(closing) else None,
           recontact_steps=touches,full=completed and not free,
           strict=bool(completed and not free and np.all(both) and prefix['both_steps']==prefix['open_steps']
                       and cumul_work>0 and np.max(x[:,4])<=6),
           release_only_ok=completed and free,
           passive_after_release_deg=x[detached_at-1,1] if detached_at is not None else None,
           elapsed_free_s=(step-detached_at)*DT if detached_at is not None else None)
    return result,x,y
def run(task):
    name,mode,opt,stamp=task
    prefix=read(OUT/(name+'_open.json'))
    k=name+'_'+mode
    path=OUT/(k+'.json')
    if path.is_file():
        z=read(path)
        assert z['code_sha']==stamp and z['opt']==opt and z['integration_sha']==prefix['integration_sha']
        assert sha((OUT/z['array']).read_bytes())==z['array_sha']
        return z
    start=time.monotonic()
    assert verify()==prefix['source_build']
    res,x,y=simulate(prefix,mode,opt)
    f=OUT/(k+'.npz')
    res.update(case=name,array=f.name,array_sha=store(f,dense=x,film=y),at=now(),
               code_sha=stamp,wall_s=round(time.monotonic()-start,3))
    put(path,res)
    print(now(),k,res['full'],res['reason'],round(res['end_deg'],3),len(res['missing_steps']),flush=True)
    return res
def campaign(label,variants,names):
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stamp=sha(P(__file__).read_bytes())
        tasks=[(k,m,o,stamp) for k in names for m,o in variants.items() if read(OUT/(k+'_open.json'))['ready']]
        spec=dict(script_sha=stamp,variants=variants,columns=COLS,phases=PHASES,jobs=[t[:2] for t in tasks])
        dst=P(label+'.plan.json')
        if dst.exists():assert read(dst)==json.loads(encode(spec))
        else:put(dst,spec)
        with ProcessPoolExecutor(max_workers=5) as pool:
            futures=[pool.submit(run,t) for t in tasks]
            rows=[]
            for pending in as_completed(futures):
                rows.append(pending.result())
                put(P(label+'.progress.json'),dict(at=now(),n=len(rows),planned=len(tasks)))
        put(P(label+'.done.json'),dict(at=now(),n=len(rows),planned=len(tasks),order=spec['jobs']))
if __name__=='__main__':
    assert read('opening.done.json')['count']==12
    opts=dict(speed=1.8,lead=.40)
    names=['pull15_40','pull60_40','push25_40','pull60_93','pull60_403']
    names+=[k for k in inputs() if k not in names]
    campaign('paired',{'return':opts,'free':opts,'station':opts},names)
