"""Retarget the parked portion of the source pull reference to the existing rigid fixture."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .prepare_scene import ARM, IK, build, settings


PHASES = ('pregrasp', 'approach_arm', 'grasp', 'open', 'hold', 'release', 'retreat_arm',
          'post_release_hold', 'stow', 'final')
DT = .02
FINAL_INTERVALS = 150


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retarget(ik, position, orientation, source_arm, free_arm):
    # J4 and J6 become nearly interchangeable as J5 crosses zero. In free space,
    # regularize them toward their continuous source angles; preserve the source
    # tool pose exactly as before throughout manipulation and release.
    proximity = np.clip(1 - abs(source_arm[4])/.16, 0., 1.) if free_arm else 0.
    if proximity == 0:
        return ik.solve(position,orientation,source_arm)
    weights = np.array([0,0,0,.025,0,.025])*proximity**2
    q = source_arm.copy()
    jp,jr = (np.zeros((3,ik.m.nv)) for _ in range(2))
    for _ in range(30):
        ik.d.qpos[ik.q] = q
        mj.mj_kinematics(ik.m,ik.d)
        mj.mj_comPos(ik.m,ik.d)
        ep = position - ik.d.site_xpos[ik.site]
        er = Rotation.from_matrix(orientation @ ik.d.site_xmat[ik.site].reshape(3,3).T).as_rotvec()
        if _ == 29:
            break
        mj.mj_jacSite(ik.m,ik.d,jp,jr,ik.site)
        j = np.vstack((jp[:,ik.v],.2*jr[:,ik.v],np.diag(weights)))
        e = np.r_[ep,.2*er,weights*(source_arm-q)]
        dq = np.linalg.solve(j.T@j + np.eye(6)*1e-6,j.T@e)
        if abs(dq).max()<1e-8:
            break
        q = np.clip(q+dq.clip(-.12,.12),ik.bounds[:,0],ik.bounds[:,1])
    return q,float(np.linalg.norm(ep)),float(np.linalg.norm(er))


def prepare(path, fixture, output):
    meta = json.loads((path/'metadata.json').read_text())
    if (meta['episode_id'] != 'pull_60_train' or not meta['success'] or
            not meta['held_action_replay'] or meta['wm_split'] != 'train'):
        raise ValueError('Expected the successful held-target training reference pull_60_train')
    source_phase = np.load(path/'phase.npy')
    valid = np.load(path/'valid_full_interval.npy')
    first_phase = meta['phases'].index(PHASES[0])
    last_phase = meta['phases'].index(PHASES[-2])
    if tuple(meta['phases'][first_phase:last_phase+1]) != PHASES[:-1]:
        raise ValueError('Unexpected source stage order')
    selected = np.flatnonzero((source_phase >= first_phase) & (source_phase <= last_phase))
    if not len(selected) or not np.all(np.diff(selected)==1) or not valid[selected].all():
        raise ValueError('Pregrasp through stow must be a continuous set of complete intervals')
    # Each source phase label controls the interval beginning at the corresponding qpos row.
    # Retain the successor of the last stow decision before holding that endpoint for 3 s.
    start, stop = int(selected[0]), int(selected[-1])+1
    original = np.load(path/'qpos.npy',mmap_mode='r')
    model = mj.MjModel.from_xml_path(str(fixture/'fixture.xml'))
    if model.nv != 9 or model.nu != 7 or model.body('piper_base_link').parentid != 0:
        raise ValueError('Expected the registered rigid Piper with passive hinge')
    prior = json.loads((fixture/'geometry.json').read_text())
    if (prior['source_reference'] != meta['episode_id'] or prior['source_pregrasp_frames'][0] != start or
            not np.allclose(model.body('piper_base_link').pos,prior['fixture_base_xyz'],rtol=0,atol=1e-9) or
            not np.allclose(model.body('piper_base_link').quat,prior['fixture_base_quat_wxyz'],rtol=0,atol=1e-9)):
        raise ValueError('Source reference and physical fixture placement disagree')
    source = build(settings('mobile',1))
    data = mj.MjData(source)
    site = source.site('p4_grasp').id
    arm = np.asarray([source.joint(n).qposadr.item() for n in ARM])
    fingers = np.asarray([source.joint(f'piper_gripper_joint{i}').qposadr.item() for i in (1,2)])
    hinge = source.joint('door_single_hinge').qposadr.item()
    ik = IK(model)
    stow = int(np.flatnonzero(source_phase==last_phase)[0]) - start
    home_arm = source.key('home').qpos[arm].copy()
    home_width = float(source.key('home').qpos[fingers[0]] - source.key('home').qpos[fingers[1]])
    endpoint_width = float(original[stop,fingers[0]] - original[stop,fingers[1]])
    m = len(selected)
    n = m + FINAL_INTERVALS + 1
    q = np.repeat(source.key('home').qpos[None],n,axis=0)
    q[:,:3] = prior['virtual_root_xyz']
    q[:,3:7] = prior['virtual_root_quat_wxyz']
    gain = np.empty((n,6,3))
    err = np.zeros((n,2))
    for i in range(m+1):
        source_q = original[start+i]
        data.qpos[:] = source_q
        mj.mj_kinematics(source,data)
        target, rotation = data.site_xpos[site], data.site_xmat[site].reshape(3,3)
        width = source_q[fingers[0]] - source_q[fingers[1]]
        if i <= stow:
            free_arm = meta['phases'][source_phase[start+i]] == 'pregrasp'
            angles, err[i,0], err[i,1] = retarget(ik,target,rotation,source_q[arm],free_arm)
            if i == stow:
                stow_start_offset = angles - source_q[arm]
        else:
            # P6 stow is a joint-space task that folds first, then swings J1 to home.
            u = (i-stow)/(m-stow)
            weight = u**3 * (10-15*u+6*u*u)
            angles = source_q[arm] + (1-weight)*stow_start_offset + weight*(home_arm-original[stop,arm])
            width += weight*(home_width-endpoint_width)
            if i == m:
                angles,width = home_arm,home_width
            ik.d.qpos[ik.q] = angles
            mj.mj_kinematics(model,ik.d)
            mj.mj_comPos(model,ik.d)
            err[i,0] = np.linalg.norm(target-ik.d.site_xpos[ik.site])
            err[i,1] = Rotation.from_matrix(rotation@ik.d.site_xmat[ik.site].reshape(3,3).T).magnitude()
        q[i,arm] = angles
        q[i,fingers] = [width/2,-width/2]
        q[i,hinge] = source_q[hinge]
        jp,jr = (np.zeros((3,model.nv)) for _ in range(2))
        mj.mj_jacSite(model,ik.d,jp,jr,ik.site)
        j = np.vstack((jp[:,ik.v],.12*jr[:,ik.v]))
        envelope = np.clip(np.linalg.norm(angles-source.key('home').qpos[arm])/.25,0.,1.)
        gain[i] = envelope*np.linalg.solve(j.T@j + np.eye(6)*.01**2, jp[:,ik.v].T)
    q[m+1:],gain[m+1:],err[m+1:] = q[m],gain[m],err[m]
    # All retained articulated coordinates are scalar hinge/slide coordinates.
    # The synthetic root never moves. Terminal hold starts with the first fully stationary interval.
    v = np.zeros((n,source.nv))
    v[:m,6:] = np.gradient(q[:m+1,7:],DT,axis=0)[:-1]
    phase = np.r_[source_phase[selected]-first_phase,np.full(FINAL_INTERVALS+1,len(PHASES)-1,dtype=int)]
    per_phase = {}
    for k,name in enumerate(PHASES):
        intervals = np.flatnonzero(phase[:-1]==k)
        if not len(intervals) or np.any(np.diff(intervals)!=1):
            raise ValueError(f'Missing or noncontiguous phase {name}')
        a,b = int(intervals[0]),int(intervals[-1])+1
        sl = slice(a,b+1)
        per_phase[name] = dict(first_frame=a, end_frame_exclusive=b, seconds=(b-a)*DT,
                max_tcp_error_m=float(err[sl,0].max()), max_rotation_error_rad=float(err[sl,1].max()),
                max_arm_increment_rad=float(np.max(abs(np.diff(q[sl][:,arm],axis=0)))),
                min_arm_limit_margin_rad=float(np.minimum(q[sl][:,arm]-ik.bounds[:,0],
                                                          ik.bounds[:,1]-q[sl][:,arm]).min()),
                reference_hinge_start_deg=float(np.rad2deg(q[a,hinge])),
                reference_hinge_end_deg=float(np.rad2deg(q[b,hinge])))
    if (not all(np.isfinite(x).all() for x in (q,v,gain,err)) or
            err[:stow+1,0].max() > .002 or err[:stow+1,1].max() > .02 or
            any(x['min_arm_limit_margin_rad'] < -1e-9 for x in per_phase.values())):
        raise ValueError(f'Retarget exceeds the source fixture IK limits: {per_phase}')
    with np.load(fixture/'pregrasp.npz') as old:
        prefix = len(old['qpos'])
        prefix_error = float(np.max(np.abs(q[:prefix]-old['qpos'])))
        prefix_gain_error = float(np.max(np.abs(gain[:prefix]-old['arm_gain'])))
    if any(x['max_arm_increment_rad']>.1 for x in per_phase.values()):
        raise ValueError(f'Unresolved discontinuity in retargeted arm: {per_phase}')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)/'output'
        dest.mkdir()
        np.savez(dest/'reference.npz',qpos=q,qvel=v,arm_gain=gain,phase=phase,phase_names=np.asarray(PHASES))
        report = dict(task='PiperH-Desk-Hybrid-v1', direction='pull', reference=meta['episode_id'],
                model='rigid fixed Piper H and nominal passive pull door', mujoco=mj.__version__,
                target_angle_deg=meta['target_angle_deg'], source_first_frame=start, source_endpoint_frame=stop,
                source_qpos_sha256=digest(path/'qpos.npy'), source_phase_sha256=digest(path/'phase.npy'),
                fixture_xml_sha256=digest(fixture/'fixture.xml'), frames=n, decisions=n-1,
                duration_s=(n-1)*DT, sample_s=DT, final_stationary_intervals=FINAL_INTERVALS,
                max_tcp_error_m=float(err[:stow+1,0].max()),max_rotation_error_rad=float(err[:stow+1,1].max()),
                tcp_error_scope='through end of post_release_hold; stow and final are joint-space tasks',
                virtual_root_xyz=prior['virtual_root_xyz'],virtual_root_quat_wxyz=prior['virtual_root_quat_wxyz'],
                prefix_qpos_max_error=prefix_error,prefix_gain_max_error=prefix_gain_error,
                singularity_handling='During free-space pregrasp, regularize J4/J6 toward source angles as |J5| falls below 0.16 rad; retain exact IK during grasp and opening.',
                stow='Follow P6 source joint-space fold then J1 swing with quintic bias transition from rigid-fixture wrist/arm offset to exact source arm home and full jaw home width.',
                final_arm_and_full_width=np.r_[q[m,arm],q[m,fingers[0]]-q[m,fingers[1]]].tolist(),
                terminal_max_abs_velocity=float(np.max(abs(v[m:]))), stages=per_phase,
                geometry_scope='Offline FK/IK of frozen source motion at the nominal fixture, before closed-loop integration.',
                reference_sha256=digest(dest/'reference.npz'))
        (dest/'geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        dest.rename(output)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source_reference','fixture','output'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    r = prepare(args.source_reference,args.fixture,args.output)
    print(json.dumps(r))
