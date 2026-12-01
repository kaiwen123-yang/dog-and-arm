"""Source-side cross-check of rigid mount gain, sensor history, and native bilateral contact inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from learning.b0.contact_policy import DoorMotions, STANCE_ARM, build_actor, sensor
from learning.b0.model import RobotRepresentation, full_state, tensor
from learning.b0.physics import ActionMap, make_model
from learning.b0.stance_arm import ReferenceArmMap

from .export_policy import add_samples
from .history import DeskHistory
from .policy import file_sha256


def history_parity(manifest, rep, mapping):
    # An oblique virtual root exposes sign / frame errors that a level root could hide.
    quat = np.array([.95,.08,-.12,.23])
    quat /= np.linalg.norm(quat)
    history = DeskHistory(manifest, quat)
    observed, errors = [], []
    previous = np.zeros(23)
    terms = [3,6,30,54]
    labels = ('gravity','root_omega','q_minus_home','qvel','previous')
    for i in range(15):
        joint = mapping.offset[16:22] + mapping.scale[16:22]*np.array([.12,-.15,.18,.08,-.04,.09])*(1+.04*i)
        velocity = np.array([.03,-.07,.05,-.02,.04,-.03]) * (1 + .1*i)
        width, width_v = .047+i*.0004, .02
        q = np.zeros(32)
        q[3:7] = quat
        q[7:31] = manifest['home_q24']
        q[mapping.q[16:22]] = joint
        q[-3:-1] = [width/2,-width/2]
        v = np.zeros(31)
        v[mapping.dof[16:22]] = velocity
        v[-3:-1] = [width_v/2,-width_v/2]
        expected = sensor(rep,full_state(tensor(q[None], 'cpu'),tensor(v[None],'cpu')),
                          tensor(previous[None],'cpu'))[0].numpy()
        observed.append(expected)
        reference = np.array(([observed[0]]*max(10-len(observed),0)+observed)[-10:])
        result = history.update(joint, width, velocity, width_v)
        errors.append([float(np.max(np.abs(t))) for t in np.split(result-reference,terms,axis=1)])
        if i >= 3 and i % 3 == 0:
            target = np.r_[joint + .009, width-.0002]
            history.applied_target(target)
            previous[16:] = (target-mapping.offset[16:])/mapping.scale[16:]
    return dict(steps=len(observed),joint_names=manifest['joint_names24'],root_quat_wxyz=quat.tolist(),
                applied_after_ticks=[3,6,9,12], initially_unsent_ticks=[0,1,2,3],
                per_term_max_abs=dict(zip(labels,np.max(errors,axis=0).tolist())))


@torch.inference_mode()
def run(args):
    manifest = json.loads((args.bundle/'manifest.json').read_text())
    torch.set_num_threads(1)
    model = make_model()
    rep = RobotRepresentation(model,'cpu')
    mapping = ActionMap(model)
    with np.load(args.reference) as f:
        source = ReferenceArmMap(model,f['qpos'])
        gain = f['arm_gain']
        shift = np.array([.0004, -.0007, .0005])
        exact = source.direction(np.arange(len(gain)), f['qpos'][:,:3] - shift)
        predicted = np.clip(gain @ shift, -.05,.05)
        gerr = np.max(np.abs(source.gain-gain),axis=(1,2))
        jerr = np.max(np.abs(exact-predicted),axis=1)
    h = history_parity(manifest,rep,mapping)
    report = dict(reference_sha256=file_sha256(args.reference), frames=len(gain), shift_xyz_m=shift.tolist(),
                  gain_shape=list(gain.shape), max_gain_entry_rad_per_m=float(gerr.max()),
                  max_gain_error_frame=int(np.argmax(gerr)), max_correction_error_rad=float(jerr.max()),
                  peak_fixed_correction_rad=float(abs(predicted).max()), history=h)
    report['passed'] = bool(gerr.max()<1e-6 and jerr.max()<1e-7 and max(h['per_term_max_abs'].values())<1e-6)
    if file_sha256(args.checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Expected frozen u1 checkpoint')
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg = checkpoint['cfg']
    actor,_ = build_actor(rep,cfg,model,'cpu')
    actor.load_state_dict(checkpoint['actor'],strict=True)
    actor.eval()
    paths = [args.references/name for name in cfg['references']]
    bank = DoorMotions(paths,rep,'cpu',actor_schema=STANCE_ARM,reference_tail=manifest['reference_tail'])
    force_evidence = json.loads(args.contacts.read_text())
    rows = []
    for path in paths:
        side = bank.metas[path.name]['task']
        step, _, _, left, right, _ = force_evidence[side]['bilateral_decision_boundary']
        if step % 10 or min(left,right) <= 0:
            raise ValueError('Expected known bilateral contact at a native decision boundary')
        add_samples(bank, rep, actor, path, args.native/side/'full'/'nominal', None, mapping, rows,
                    selection=[('bilateral_contact',int(step)//10)])
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez(args.output/'contact_samples.npz', **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    report['contacts'] = [{'side':r['clip'],'frame':r['frame'],'original_vs_logged_raw_max_abs':r['historic_raw_max_abs']} for r in rows]
    (args.output/'desk_mapping_parity.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report))
    return report['passed']


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('bundle','reference','checkpoint','references','native','contacts','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
