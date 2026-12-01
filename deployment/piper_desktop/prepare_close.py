"""Plan a new fixed-arm regrasp and close reference from a completed opening end state."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .prepare_scene import IK, settings


DT = .02
PHASE_SECONDS = dict(pregrasp=9., approach_arm=4., grasp=3., close=42., hold=3.,
                     release=2.5, retreat_arm=3.5, post_release_hold=3., stow=7., final=3.5)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def smooth(u):
    u = np.clip(u,0.,1.)
    return u**3*(10-15*u+6*u*u)


def arc_progress(t, duration):
    """Integrate a symmetric two-second half-cosine angular-speed ramp."""
    ramp = 2.
    if t > duration/2:
        return 1.-arc_progress(duration-t,duration)
    if t >= ramp:
        return (t-ramp/2)/(duration-ramp)
    return (t/2 - ramp*np.sin(np.pi*t/ramp)/(2*np.pi))/(duration-ramp)


def prepare(fixture, opening, bundle, output):
    if output.exists():
        raise FileExistsError(output)
    scene = fixture/'fixture.xml'
    judge = json.loads((opening/'judge.json').read_text())
    if not judge['success'] or judge['domain']!='fixed-arm simulation':
        raise ValueError('Expected a completed and judged fixed-arm opening')
    model = mj.MjModel.from_xml_path(str(scene))
    if (model.nq,model.nv,model.nu)!=(9,9,7):
        raise ValueError('Expected the registered fixed Piper and passive door')
    ik = IK(model)
    data = mj.MjData(model)
    start = np.load(opening/'trajectory.npz')['qpos'][-1].copy()
    hinge = model.joint('door_single_hinge').qposadr.item()
    fingers = np.array([model.joint(f'piper_gripper_joint{i}').qposadr.item() for i in (1,2)])
    if model.joint('door_single_hinge').id in model.actuator_trnid[:,0]:
        raise ValueError('Door must be passive')
    data.qpos[:] = start
    mj.mj_forward(model,data)
    angle0 = float(start[hinge])
    if not np.isclose(np.rad2deg(angle0),judge['final_angle_deg'],rtol=0,atol=1e-6):
        raise ValueError('Opening terminal state does not match its adjudicated angle')
    initial_width = start[fingers[0]]-start[fingers[1]]
    start_arm = start[ik.q].copy()
    virtual = json.loads((fixture/'geometry.json').read_text())
    manifest = json.loads((bundle/'manifest.json').read_text())
    home24 = np.array(manifest['home_q24'])
    home, home_width = home24[16:22], home24[22]-home24[23]
    cfg = settings('mobile',1)
    horizontal = Rotation.from_euler('y',np.pi/2).as_matrix()
    tool = horizontal @ Rotation.from_euler('y',cfg.get('tool_pitch_deg',0),degrees=True).as_matrix()

    def pose(theta, stand_off=0., lift=0., yaw_offset=0.):
        # FK is evaluated on the passive-hinge geometry, independent of the old opening motion.
        data.qpos[hinge] = theta
        mj.mj_kinematics(model,data)
        position = data.site('door_single_front_handle').xpos.copy() + [-stand_off,0.,lift]
        yaw = cfg['tool_yaw_start_deg'] + cfg['tool_yaw_door_ratio']*np.rad2deg(theta) + yaw_offset
        return position,Rotation.from_euler('z',yaw,degrees=True).as_matrix()@tool

    approach_yaw = cfg['retreat_yaw_deg']-cfg['tool_yaw_door_ratio']*np.rad2deg(angle0)
    pos,rot = pose(angle0,.1,.04,approach_yaw)
    park,pe,re = ik.solve(pos,rot,np.array([-2.4,1.6,-1.3,-.9,-.8,.7]))
    if pe>.0002 or re>.002:
        raise ValueError('Open-door pregrasp pose unreachable')
    rotated = start_arm.copy()
    rotated[0] = park[0]
    # Source actor supplies the learned closing residual (approximately 12 mm). These widths
    # condition the actor and never enter a stand-alone hard-coded jaw controller.
    wide, held = .094, .022
    last_arm = start_arm.copy()
    release_arm = None
    qrows, gains, ids, errors = [], [], [], []
    unexpected,first_contact,min_margin = [],{},np.inf
    contact = mj.MjData(model)
    # Reuse the frozen policy's native joint order; q[:7] represents a stationary virtual root.
    template = np.r_[virtual['virtual_root_xyz'],virtual['virtual_root_quat_wxyz'],home24,0.]
    for k,(phase,duration) in enumerate(PHASE_SECONDS.items()):
        count = round(duration/DT)
        for j in range(count+int(k==len(PHASE_SECONDS)-1)):
            t,u = j*DT,j/count
            theta = angle0 if phase in ('pregrasp','approach_arm','grasp') else 0.
            pe = re = 0.
            width = wide
            if phase=='pregrasp':
                # Keep the arm folded for the initial base-joint rotation. Only unfold
                # once the elbow's swing plane is clear of the open leaf.
                yaw_fraction = smooth((t-.8)/3.2)
                extension = smooth((t-4.)/4.6)
                angles = start_arm + yaw_fraction*(rotated-start_arm) + extension*(park-rotated)
                width = initial_width + smooth(t/2.)*(wide-initial_width)
            elif phase=='stow':
                fold = smooth(t/3.5)
                turn = smooth((t-3.5)/3.3)
                angles = release_arm.copy()
                angles[1:] += fold*(home[1:]-release_arm[1:])
                angles[0] += turn*(home[0]-release_arm[0])
                width = wide + smooth(u)*(home_width-wide)
            elif phase=='final':
                angles,width = home,home_width
            else:
                away=lift=yaw=0.
                if phase=='approach_arm':
                    back = 1.-smooth(t/3.5)
                    away,lift,yaw = .1*back,.04*back,approach_yaw*back
                elif phase=='grasp':
                    width = wide + smooth(t/2.)*(held-wide)
                elif phase=='close':
                    theta = angle0*(1.-arc_progress(t,duration))
                    width = held
                elif phase=='hold':
                    width = held
                elif phase=='release':
                    width = held + smooth(t/1.8)*(wide-held)
                elif phase in ('retreat_arm','post_release_hold'):
                    back = smooth(t/3.2) if phase=='retreat_arm' else 1.
                    # At a closed leaf the normal approach direction is world +X.
                    away,lift = .11*back,.025*back
                pos,rot = pose(theta,away,lift,yaw)
                angles,pe,re = ik.solve(pos,rot,last_arm)
                if phase=='post_release_hold':
                    release_arm = angles.copy()
            last_arm = angles.copy()
            qr=template.copy()
            qr[23:29],qr[29:31],qr[31] = angles,[width/2,-width/2],theta
            qrows.append(qr)
            ids.append(k)
            errors.append([pe,re])
            contact.qpos[ik.q],contact.qpos[fingers],contact.qpos[hinge] = angles,qr[29:31],theta
            mj.mj_forward(model,contact)
            for c in contact.contact:
                names = tuple(model.geom(g).name for g in c.geom)
                if not any(n.startswith('piper_') for n in names):
                    continue
                bar = ('door_single_front_handle_grip' in names and any(n.startswith('piper_gripper_link') for n in names))
                if not (bar and phase in ('grasp','close','hold','release')):
                    unexpected.append((len(qrows)-1,names))
                first_contact.setdefault(phase,(len(qrows)-1,names))
            min_margin=min(min_margin,float(np.minimum(angles-ik.bounds[:,0],ik.bounds[:,1]-angles).min()))
            jp,jr = (np.zeros((3,model.nv)) for _ in range(2))
            mj.mj_jacSite(model,contact,jp,jr,ik.site)
            jac=np.vstack((jp[:,ik.v],.12*jr[:,ik.v]))
            gate=np.clip(np.linalg.norm(angles-home)/.25,0.,1.)
            gains.append(gate*np.linalg.solve(jac.T@jac+np.eye(6)*.01**2,jp[:,ik.v].T))
    q=np.asarray(qrows)
    phase=np.asarray(ids)
    errors=np.asarray(errors)
    max_step=np.max(abs(np.diff(q[:,23:29],axis=0)),axis=0)
    if not np.isfinite(q).all() or min_margin < -1e-9 or max_step.max()>.1 or errors[:,0].max()>.0006 or errors[:,1].max()>.005 or unexpected:
        bad=np.argmax(errors[:,0]);badstep=np.unravel_index(np.argmax(abs(np.diff(q[:,23:29],axis=0))),(len(q)-1,6))
        raise ValueError(f'Invalid path: margin={min_margin}, max increments={max_step} at {badstep}, errors={errors.max(axis=0)} worst frame {bad}, prohibited contacts={unexpected[:5]}')
    v=np.zeros((len(q),31))
    v[:,6:]=np.gradient(q[:,7:],DT,axis=0)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest=Path(tmp)/'out'
        dest.mkdir()
        np.savez(dest/'reference.npz',qpos=q,qvel=v,arm_gain=gains,phase=phase,phase_names=np.asarray(list(PHASE_SECONDS)))
        report=dict(task='PiperH-Desk-Hybrid-v1/close-v1',direction='regrasp_close',source_opening=opening.name,
           opening_trajectory_sha256=sha(opening/'trajectory.npz'),opening_judge_sha256=sha(opening/'judge.json'),
           fixture_sha256=sha(scene), start_angle_deg=np.rad2deg(angle0), target_deg=0., start_gripper_width_m=initial_width,
           start_arm_rad=start_arm.tolist(), goal_grasp_ref_width_m=held, goal_open_ref_width_m=wide,
           duration_s=(len(q)-1)*DT, decisions=len(q)-1,phase_seconds=PHASE_SECONDS, source='new passive-hinge FK, fresh continuous IK, timed closure arc',
           start_standoff_world_m=[-.1,0,.04], start_standoff_yaw_deg=cfg['retreat_yaw_deg'], commanded_duration_close_s=PHASE_SECONDS['close'],
           max_ik_position_error_m=errors[:,0].max(), max_ik_rotation_error_rad=errors[:,1].max(),
           max_joint_increment_rad=max_step.tolist(), minimum_arm_limit_margin_rad=min_margin,first_static_contacts=first_contact,
           prohibited_static_contacts=len(unexpected),fixture_scope='sampled kinematic clearance; contact force and closure are evaluated by simulation',
           reference_sha256=sha(dest/'reference.npz'))
        (dest/'geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        dest.rename(output)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fixture','opening','bundle','output'):
        parser.add_argument(name,type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())),allow_nan=False))
