"""Batch-one FP32 motion-only inference. This module has no hardware or simulator dependency."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _rotation(q):
    """Rotation matrices for wxyz quaternions; preserves leading dimensions."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    s = 2.0 / np.sum(q * q, axis=-1)
    return np.stack((1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w),
                     s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w),
                     s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)), axis=-1).reshape(*q.shape[:-1], 3, 3)


def build_goal(reference, frame, root_xyz, root_quat_wxyz, phase_rate=1.0, reference_tail='zero'):
    """Use the source clip's 20-ms grid. Fractional playback holds the preceding source sample."""
    q, v, gain = (reference[k] for k in ('qpos', 'qvel', 'arm_gain'))
    xyz = np.asarray(root_xyz, np.float32)
    quat = np.asarray(root_quat_wxyz, np.float32)
    if xyz.shape != (3,) or quat.shape != (4,) or not np.isfinite(xyz).all() or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4):
        raise ValueError('Expected a finite root translation and unit wxyz quaternion')
    if not np.isfinite(phase_rate) or phase_rate < 0 or not (0 <= frame < len(q)):
        raise ValueError('Reference exhausted or invalid playback rate')
    if reference_tail not in ('zero', 'official_clip_last'):
        raise ValueError('Unknown reference tail')
    window = np.floor(frame + np.arange(10) * (5 * phase_rate)).astype(np.int64)
    idx = np.minimum(window, len(q) - 1)
    content = np.concatenate((q[idx, 7:31], v[idx, 6:30] * phase_rate), axis=1)
    relative = _rotation(quat).T @ _rotation(q[idx, 3:7])
    rotation = relative[:, :, :2].reshape(10, 6)
    if reference_tail == 'zero':
        content[window >= len(q)] = 0
        rotation[window >= len(q)] = 0
    delta = gain[idx[0]] @ (q[idx[0], :3] - xyz)
    return np.concatenate((content.ravel(), rotation.ravel(), delta.clip(-.05, .05))).astype(np.float32)


def source_history(qpos, qvel, previous, home):
    """Native MuJoCo decision states, latest last; qvel free-root omega is body-frame."""
    q, v, a = (np.asarray(x, np.float32) for x in (qpos, qvel, previous))
    if q.shape != (10,32) or v.shape != (10,31) or a.shape != (10,23):
        raise ValueError('Expected ten native decision states and their preceding commands')
    gravity = -_rotation(q[:,3:7])[:,2,:]
    return np.concatenate((gravity, v[:,3:6], q[:,7:31] - np.asarray(home, np.float32), v[:,6:30], a), axis=-1)


def _mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.LayerNorm(width), nn.GELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class MotionActor(nn.Module):
    def __init__(self, manifest):
        super().__init__()
        hidden = manifest['actor_hidden']
        self.encoder = _mlp(546, hidden, 32)
        self.decoder = _mlp(802, hidden, 23)
        self.obs_eps, self.goal_eps = manifest['obs_eps'], manifest['goal_eps']
        self.stance_arm_gain = manifest['stance_arm_gain']
        for name, shape in [('obs_mean',(1,77)), ('obs_std',(1,77)),
                            ('goal_mean',(1,546)), ('goal_std',(1,546)),
                            ('standard_action',(23,)), ('home_action',(23,)),
                            ('reference_offset',(7,)), ('reference_scale',(7,))]:
            self.register_buffer(name, torch.empty(shape, dtype=torch.float32))

    def forward(self, history, goal):
        latent = torch.tanh(self.encoder((goal-self.goal_mean) / (self.goal_std+self.goal_eps)))
        normalized = (history-self.obs_mean) / (self.obs_std+self.obs_eps)
        residual = self.decoder(torch.cat((latent, normalized.flatten(start_dim=1)), dim=1))
        pose = torch.cat((goal[:,16:22], goal[:,22:23]-goal[:,23:24]), dim=1)
        base = torch.cat((self.home_action[:16].expand_as(goal[:,:16]),
                          (pose-self.reference_offset) / self.reference_scale), dim=1)
        action = base + self.standard_action * residual
        arm = action[:,16:22] + self.stance_arm_gain * goal[:,-6:] / self.reference_scale[:6]
        return torch.cat((action[:,:16], arm, action[:,22:]), dim=1)


class Policy:
    def __init__(self, bundle_dir, device='cpu'):
        root = Path(bundle_dir)
        self.manifest = json.loads((root/'manifest.json').read_text())
        m = self.manifest
        if m['format'] != 'piper-stance-arm-u1-v1':
            raise ValueError('Unexpected policy format')
        for name, digest in m['file_sha256'].items():
            if file_sha256(root/name) != digest:
                raise ValueError(f'Corrupt bundle member: {name}')
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.actor = MotionActor(m)
        self.actor.load_state_dict(torch.load(root/'actor.pt', map_location='cpu', weights_only=True), strict=True)
        self.actor.to(self.device).eval().requires_grad_(False)
        self.offset = np.asarray(m['action_offset'], np.float64)
        self.scale = np.asarray(m['action_scale'], np.float64)
        self.references = {}
        for name in m['references']:
            with np.load(root/f'{name}.npz', allow_pickle=False) as arrays:
                self.references[name] = {key: arrays[key] for key in arrays.files}

    def goal(self, clip, frame, root_xyz, root_quat_wxyz, phase_rate=1.0):
        return build_goal(self.references[clip], frame, root_xyz, root_quat_wxyz,
                          phase_rate, self.manifest['reference_tail'])

    @torch.inference_mode()
    def predict(self, history, goal):
        history, goal = (np.asarray(x, np.float32) for x in (history, goal))
        if history.shape != (10,77) or goal.shape != (546,) or not np.isfinite(history).all() or not np.isfinite(goal).all():
            raise ValueError('Expected finite [10,77] history and [546] goal')
        h, g = (torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(self.device) for x in (history, goal))
        raw = self.actor(h, g)[0].cpu().numpy()
        if not np.isfinite(raw).all():
            raise FloatingPointError('Nonfinite actuator prediction')
        clipped = np.clip(raw, -1, 1)
        target7 = self.offset[16:] + self.scale[16:] * clipped[16:]
        return raw, clipped, target7
