"""Offline export using the original MuJoCo model, SuperMimic representation and B0 actor."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from learning.b0.contact_policy import DoorMotions, STANCE_ARM, StanceArmActor, build_actor, sensor
from learning.b0.model import RobotRepresentation, full_state, tensor
from learning.b0.physics import ActionMap, make_model
from supermimic.tasks.task_spec import build_actor_obs_td

from .policy import MotionActor, file_sha256


def sampled_decisions(path):
    result = json.loads((path/'result.json').read_text())
    if not result['passed'] or result['start_substep'] or result['first_failure'] or result['backend'] != 'native':
        raise ValueError(f'Expected original successful native full episode: {path}')
    selected = [('reset', 0)]
    start = 0
    for event in result['events']:
        if event['phase'] in ('grasp', 'open', 'release'):
            selected.append((event['phase'], ((start+event['end_step'])//2)//10))
        start = event['end_step']
    return selected + [('last_executed', result['policy_calls']-1)]


def add_samples(bank, rep, actor, path, raw, result_dir, mapping, rows, *, selection=None):
    q, v, a, logged, steps = (np.load(raw/f'{name}.npy', mmap_mode='r') for name in
                               ('qpos','qvel','clipped_action','raw_action','physics_step'))
    valid_count = int(bank.motion_ends[bank.ids[path.name]]) - bank.starts[path.name]
    if selection is None:
        selection = sampled_decisions(result_dir)
        # Native success may precede the last reference slot. Exercise the exact mask separately.
        selection.append(('reference_terminal_mask', valid_count-1))
    for phase, frame in selection:
        observed = len(logged)-1 if phase == 'reference_terminal_mask' else frame
        if steps[observed] != observed*10:
            raise ValueError('Native replay is not on the 20 ms decision grid')
        indices = np.maximum(0, np.arange(observed-9,observed+1))
        hq, hv = np.asarray(q[indices]), np.asarray(v[indices])
        previous = np.zeros((10,23))
        prior = indices > 0
        previous[prior] = a[indices[prior]-1]
        tq, tv = tensor(hq,'cpu'), tensor(hv,'cpu')
        hist = sensor(rep,full_state(tq,tv),tensor(previous,'cpu'))
        absolute = torch.tensor([bank.starts[path.name]+frame])
        _, goal = bank.goals(rep, absolute, tq[-1:,:7], tq[-1:,31])
        source_raw = actor.raw(build_actor_obs_td({'motion':goal},hist[None]))[0].detach().numpy()
        actual = phase != 'reference_terminal_mask'
        if actual and not np.allclose(source_raw,logged[frame],rtol=2e-5,atol=2e-5):
            raise ValueError(f'Source no longer reproduces original raw action at {path.name}:{frame}, max error {np.max(abs(source_raw-logged[frame]))}')
        clipped = np.clip(source_raw,-1,1)
        rows.append(dict(clip=path.name, phase=phase, frame=frame, observed_frame=observed,
                         qpos=hq, qvel=hv, previous=previous, history=hist.numpy(), goal=goal[0].numpy(),
                         raw=source_raw, clipped=clipped, target7=mapping.offset[16:]+mapping.scale[16:]*clipped[16:],
                         historic_raw_max_abs=float(abs(source_raw-logged[frame]).max()) if actual else np.nan))


@torch.inference_mode()
def export(args, dest):
    checkpoint_sha = file_sha256(args.checkpoint)
    config_sha = file_sha256(args.config)
    if (checkpoint_sha != 'c95671dbeefe8bdb7738c677f8447ec396d87119e0caaad4969a77ed71ed9f07'
            or config_sha != '5c7184c16a26994af64786d3a47dfb2f9c9aadad90e2b7ca00d0eba63a4e5b23'):
        raise ValueError('Wrong source file; expected the frozen historical u1 checkpoint and its actual_config')
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = weights['cfg']
    config = json.loads(args.config.read_text())
    if (args.checkpoint.name != 'checkpoint_000001.pt' or weights['updates'] != 1 or
        cfg != config['cfg'] or cfg['actor_goal_schema'] != STANCE_ARM or
        cfg['references'] != ['pull_60_train','push_25_train'] or cfg['policy_dt'] != .02 or
        cfg['history_length'] != 10):
        raise ValueError('Expected the registered u1 checkpoint, actual_config and source schema')
    paths = [args.references/s for s in cfg['references']]
    model = make_model()
    mapping = ActionMap(model)
    rep = RobotRepresentation(model, 'cpu')
    actor, _ = build_actor(rep, cfg, model, 'cpu')
    if not isinstance(actor, StanceArmActor) or hasattr(actor, 'planar_feedback'):
        raise ValueError('Only the 546-column motion StanceArmActor is supported')
    actor.load_state_dict(weights['actor'], strict=True)
    actor.eval()
    tail = cfg.get('reference_tail', 'zero')
    bank = DoorMotions(paths, rep, 'cpu', actor_schema=STANCE_ARM, reference_tail=tail)
    m = dict(format='piper-stance-arm-u1-v1', source='recovery_b_stance_u1_r1/checkpoint_000001.pt',
             checkpoint_sha256=checkpoint_sha, config_sha256=config_sha,
             joint_names24=rep.fk.joint_names, home_q24=model.key('home').qpos[7:31].tolist(),
             action_names=mapping.names, action_offset=mapping.offset.tolist(), action_scale=mapping.scale.tolist(),
             home_action=actor.home_action.tolist(), references=cfg['references'], reference_tail=tail,
             policy_dt=.02, lookahead_stride=5, history_length=10, history_newest_last=True,
             history_initialization='repeat measured reset sensor, zero preceding commands',
             history_previous='normalized post-clip command actually applied at preceding boundary',
             actor_hidden=cfg['actor_hidden'], stance_arm_gain=actor.stance_arm_gain,
             goal_eps=actor.goal_normalizers['motion'].eps, obs_eps=actor.obs_normalizer.eps)
    motion = MotionActor(m)
    state = {}
    for prefix, module in [('encoder',actor.encoders['motion']),('decoder',actor.decoder)]:
        state.update({f'{prefix}.{key}': value for key,value in module.state_dict().items()})
    for name in ('standard_action','home_action','reference_offset','reference_scale'):
        state[name] = getattr(actor, name)
    for prefix, normalizer in [('goal',actor.goal_normalizers['motion']),('obs',actor.obs_normalizer)]:
        state[prefix+'_std'] = normalizer._std
        state[prefix+'_mean'] = normalizer._mean
    motion.load_state_dict(state,strict=True)
    torch.save(motion.state_dict(),dest/'actor.pt')
    rows = []
    for path in paths:
        i, start = bank.ids[path.name], bank.starts[path.name]
        end = int(bank.motion_ends[i])
        phase = np.load(path/'phase.npy')[:end-start-1]
        np.savez(dest/f'{path.name}.npz', qpos=bank.qpos[start:end].numpy(), qvel=bank.qvel[start:end].numpy(),
                 arm_gain=bank.reference_arm_map[start:end].numpy(), phase=phase,
                 phase_names=np.array(bank.metas[path.name]['phases']))
        side = bank.metas[path.name]['task']
        add_samples(bank, rep, actor, path, args.native/side/'full'/'nominal',
                    args.results/side/'full'/'nominal', mapping, rows)
    np.savez(dest/'source_samples.npz', **{key: np.stack([r[key] for r in rows]) for key in rows[0]})
    m['file_sha256'] = {p.name:file_sha256(p) for p in sorted(dest.iterdir())}
    (dest/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','config','references','native','results','output'):
        parser.add_argument('--'+name, required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; select a new bundle location')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        dest = Path(staging)/'bundle'
        dest.mkdir()
        export(args,dest)
        dest.rename(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
