"""Evaluate frozen actor output on a reference, or decompose errors in a saved closed-loop trace. Uses FK only."""
import argparse
import json
from pathlib import Path

import numpy as np
import mujoco as mj
import torch

from .history import DeskHistory
from .policy import Policy, build_goal, file_sha256


def diagnose(scene, reference, bundle, attempt=None):
    torch.set_num_threads(1)
    with np.load(reference) as arrays:
        ref = {k:arrays[k] for k in arrays.files}
    q = ref['qpos'][:-1]
    v = ref['qvel'][:-1]
    phase = ref['phase_names'][ref['phase'][:-1]]
    model = mj.MjModel.from_xml_path(str(scene))
    arm = [model.joint(f'piper_joint{i}').qposadr.item() for i in range(1,7)]
    fingers = [model.joint(f'piper_gripper_joint{i}').qposadr.item() for i in (1,2)]
    hinge = model.joint('door_single_hinge').qposadr.item()
    r,m,c = (mj.MjData(model) for _ in range(3))
    policy = Policy(bundle)
    hist = DeskHistory(policy.manifest,q[0,3:7])
    stats = {}
    failure = None
    if attempt:
        sim = json.loads((attempt/'simulation.json').read_text())
        if sim['reference_sha256']!=file_sha256(reference) or sim['phase_rate']!=1:
            raise ValueError('Expected identical original-rate reference for matching decision states')
        with np.load(attempt/'trajectory.npz') as a:
            measured = a['qpos'][:-1]
        with np.load(attempt/'commands.npz') as a:
            targets = a['target7']
        if not (len(q)==len(measured)==len(targets)):
            raise ValueError('Expected a complete saved rollout')
        judge = json.loads((attempt/'judge.json').read_text())
        if judge['failure']:
            failure = int(judge['failure']['step'])//10
    rows = []
    for i,state in enumerate(q):
        r.qpos[arm],r.qpos[fingers],r.qpos[hinge] = state[23:29],state[29:31],state[31]
        if attempt:
            m.qpos[:] = measured[i]
            target = targets[i]
        else:
            m.qpos[:] = r.qpos
            h = hist.update(state[23:29],state[29]-state[30],v[i,22:28],v[i,28]-v[i,29])
            g = build_goal(ref,i,state[:3],state[3:7])
            _,_,target=policy.predict(h,g)
            hist.applied_target(target)
        c.qpos[:] = m.qpos
        c.qpos[arm] = target[:6]
        for d in (r,m,c):
            mj.mj_kinematics(model,d)
        rt,mt,ct = (d.site('p4_grasp').xpos for d in (r,m,c))
        rh,mh = (d.site('door_single_front_handle').xpos for d in (r,m))
        actual_width = m.qpos[fingers[0]]-m.qpos[fingers[1]]
        ref_width = state[29]-state[30]
        rows.append(dict(command_minus_reference_tcp_world_mm=1000*(ct-rt),
            feedback_minus_command_tcp_world_mm=1000*(mt-ct), feedback_minus_ref_tcp_world_mm=1000*(mt-rt),
            handle_drift_world_mm=1000*(mh-rh), feedback_tcp_minus_handle_mm=1000*(mt-mh),
            command_minus_ref_arm_rad=target[:6]-state[23:29],width_command_minus_ref_mm=1000*(target[-1]-ref_width),
            width_command_mm=1000*target[-1],width_reference_mm=1000*ref_width,width_feedback_mm=1000*actual_width))
    table = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    for name in ref['phase_names']:
        mask=phase==name
        stats[str(name)]={k:dict(median=np.median(a[mask],axis=0).tolist(),min=a[mask].min(axis=0).tolist(),
                                 max=a[mask].max(axis=0).tolist()) for k,a in table.items()}
    report=dict(reference_sha256=file_sha256(reference),scene_sha256=file_sha256(scene),attempt=attempt.name if attempt else None,
       scope=('recorded decision-boundary FK, with actual and command evaluated at the same measured hinge; no dynamics integration'
              if attempt else 'perfect tracking probe: history uses constructed reference positions and velocities plus preceding predicted targets. No dynamics, contact forces or real measurements.'),
       stages=stats)
    if failure is not None and failure<len(rows):
        report['first_failure_decision']=dict(frame=failure,phase=str(phase[failure]),
            **{k:table[k][failure].tolist() for k in table})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('scene','reference','bundle','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('--attempt',type=Path)
    a=p.parse_args()
    report=diagnose(a.scene,a.reference,a.bundle,a.attempt)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
