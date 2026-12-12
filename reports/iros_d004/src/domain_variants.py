"""D004 single-factor qualification and a reduced, explicitly labelled domain study.

The D002 episode loop, judge, policy input allowlist and masked duplicate are reused.
The only plant changes here are hinge frictionloss and damping, constant per rollout.
No root, ground truth or estimated outcome enters an action. Pose programs use the
original arm reference, the policy clock and the public authorization state.
"""
import numpy as np
import mujoco as mj
from pathlib import Path
from learn import read, rt
from regular import Regular

ARMS = ('low_carry', 'high_carry', 'outboard_pregrasp', 'inboard_pregrasp',
        'wrist_lead', 'elbow_first')
NOVEL = ('low_outboard_brake', 'high_inboard_ramp')
LEVEL = {'low': 'lo', 'mid': 'mid', 'high': 'hi'}
_plant = {}


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x**3*(10.+x*(-15.+6.*x))


def window(t, start, rise, fall, end):
    return smooth((t-start)/(rise-start))*smooth((end-t)/(end-fall))


class Profile(Regular):
    def __init__(self, w, scene, params, arm, scale):
        super().__init__(w, scene, params)
        self.arm, self.amp = arm, scale
        self.peak = 0.
        self.clips = 0
        # Retiming is restricted to the initial 2 s, before K starts driving.
        # Interpolate only a subset of joints along the same nominal approach.
        if arm in ('wrist_lead', 'elbow_first'):
            idx = np.arange(101)
            t = idx + 6.*np.sin(np.pi*idx/100.)**2
            assert np.all(np.diff(t)>0) and t[-1] == 100
            for a in (range(5, 8) if arm == 'wrist_lead' else range(2, 5)):
                self.nav.ref[idx, a] = np.interp(t, idx, self.nav.ref[idx, a])

    def act(self, a):
        k = self.clock
        cmd, e, ok = super().act(a)
        cmd = cmd.copy()
        dq = np.zeros(6)
        if self.engage is None:
            if self.arm in ('low_carry', 'high_carry', *NOVEL):
                sign = -1 if self.arm.startswith('low') else 1
                # Shoulder plus counter-rotating wrist. Restore the exact K
                # carry target before nominal reaching, without a random walk.
                dq[1] = sign*.070*self.amp*window(k, 105., 160., 235., 310.)
                dq[4] = -dq[1]
            if self.arm == 'low_outboard_brake':
                cmd[0] *= 1.-.15*window(k, 235., 285., 330., 380.)
        elif not self.hold and self.arm in ('outboard_pregrasp', 'inboard_pregrasp', *NOVEL):
            sign = 1 if self.arm in ('outboard_pregrasp', 'low_outboard_brake') else -1
            dq[0] = (.035 if self.side == 'push' else -.035)*sign*window(
                k-self.engage, 25., 130., 180., 285.)
        if np.any(dq):
            original = self.off+self.scale*cmd[2:8]
            lo, hi = self.ik.bounds.T
            trial = original + dq
            bounded = np.clip(trial, lo, hi)
            self.clips += int(not np.array_equal(trial, bounded))
            self.peak = max(self.peak, float(np.max(abs(bounded-original))))
            cmd[2:8] = np.clip((bounded-self.off)/self.scale, -1., 1.)
            # Keep K's internal IK rate limiter tied to its own baseline
            # trajectory. The additive pulse is bounded and returns to zero.
        return cmd, e, ok

    def report(self):
        return dict(**super().report(), max_additive_rad=self.peak, additive_clips=self.clips)


def parent(folder, variant):
    d = folder.parent/(folder.name.rsplit('-', 1)[0]+'-'+variant)
    r = read(d/'result.json')
    assert r['key'] == d.name and r['trace'] == rt.sha(d/'trace.npz')
    assert r['plan'] == rt.sha(d/'domain_plan.json')
    return d, r


def install(native, job, variant, rows, folder):
    split = rows[0]['split']
    multi = variant.startswith('mix_')
    if multi:
        _, band, arm = variant.split('_', 2)
        assert arm in ('reference', *ARMS, *NOVEL)
        if split == 'shift_dev':
            assert arm in ('reference', 'wrist_lead', *NOVEL)
        else:
            assert arm not in NOVEL
    else:
        assert variant in ('friction', 'damping', *ARMS)
        band = 'high' if variant == 'friction' else 'mid'
        arm = variant if variant in ARMS else 'reference'
    # Qualification runs change only one factor. Mixed runs use the corresponding
    # CSV row for two physical coefficients and (if relevant) carry amplitude.
    row = next(r for r in rows if r['load'] == band and r['shift'] == 'within'
               and r['arm_profile'] == (arm if multi else 'reference'))
    applied = {}
    if variant == 'friction' or multi:
        applied['frictionloss_Nm'] = float(row['frictionloss_Nm'])
    if variant == 'damping' or multi:
        applied['damping_Nms_rad'] = float(row['damping_Nms_rad'])
    # Same carry amplitude in every cell of a within-root factorial comparison.
    if arm in ('low_carry', 'high_carry', *NOVEL):
        applied['carry_scale'] = float(row['carry_scale'])
    f = applied.get('frictionloss_Nm', 1.6)
    b = applied.get('damping_Nms_rad', .30)
    assert .1 <= f <= 3.2 and .21 <= b <= .39
    reference = 'mix_'+band+'_reference' if multi and arm != 'reference' else 'nominal'
    _, baseline = parent(folder, reference)
    assert baseline['design_root'] == row['root'] and baseline['split'] == split
    if multi and arm != 'reference':
        assert baseline['config']['frictionloss_Nm'] == f and baseline['config']['damping_Nms_rad'] == b
    job['load'] = LEVEL[band]
    # Per-process mapping. One process per native rollout, no file mutation.
    native.LEVELS[job['load']] = f
    orig = native.configuration

    def configure(w, level):
        ix = orig(w, level)
        w.m.dof_damping[ix] = b
        assert w.m.dof_frictionloss[ix] == f and w.m.dof_damping[ix] == b
        _plant.update(model=w.m, dof=ix, tcp=w.j.tcp, limits=w.j.ranges.copy(),
                      saturation=w.j.effort[w.writer.mapping.actuator_ids[16:23]].copy())
        return ix

    params = {s: list(job[s]) for s in ('pull', 'push')}
    if arm == 'high_inboard_ramp':
        # Reduce the opening angular acceleration used by D002 arc.timebase.
        for s in params:
            params[s][2] *= .9
    amplitude = applied.get('carry_scale', 1.)
    native.configuration = configure
    native.controller = lambda unused, w, s: Profile(w, s, params, arm, amplitude)
    dimensions = list(row)[list(row).index('handle_height_mm'):] + ['base_profile', 'frictionloss_Nm']
    return dict(stage='mixed_subset' if multi else 'single', arm_profile=arm,
                reference=reference, reference_trace=baseline['trace'], K_parameters=params,
                applied_factors=applied, frictionloss_Nm=f, damping_Nms_rad=b,
                csv_condition=False, csv_shift='within', csv_load=band,
                omitted_factors=[x for x in dimensions if x not in applied],
                base_change='15% approach speed pulse' if arm == 'low_outboard_brake' else 'none',
                heldout_action=arm in NOVEL, delay_substeps=0)


def first(mask):
    p = np.flatnonzero(mask)
    return int(p[0]) if len(p) else None


def tip(q):
    m = _plant['model']
    scratch = mj.MjData(m)
    out = np.empty((len(q), 3))
    for i, pose in enumerate(q):
        scratch.qpos[:] = pose
        mj.mj_kinematics(m, scratch)
        out[i] = scratch.site_xpos[_plant['tcp']]
    return out


def progress(q):
    # Remove time by sampling the executed six-joint path at equal normalized
    # arc lengths. Flat intervals do not count as additional path diversity.
    x = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    grid = np.linspace(0., x[-1], 129)
    return np.asarray([np.interp(grid, x, c) for c in q.T]).T


def measure(trace, folder, config, result):
    m, ix = _plant['model'], _plant['dof']
    f, b = float(m.dof_frictionloss[ix]), float(m.dof_damping[ix])
    assert f == config['frictionloss_Nm'] and b == config['damping_Nms_rad']
    ref, base = parent(folder, config['reference'])
    assert base['root'] == result['root'] and base['trace'] == config['reference_trace']
    with np.load(ref/'trace.npz', allow_pickle=False) as z:
        a, bq = z['applied'], z['qpos']
        barm = z['sensor'][:, 16:22].astype(float)
    u, q, s, sig = (trace[k] for k in ('applied', 'qpos', 'sensor', 'signals'))
    assert np.array_equal(bq[0], q[0])
    arm = s[:, 16:22].astype(float)
    n = min(len(u), len(a))
    j0 = first(np.any(a[:n, 2:8] != u[:n, 2:8], axis=1))
    j1 = first(np.any(abs(arm[:n]-barm[:n]) > 1.e-6, axis=1))
    state_first = first(np.any(abs(q[:n+1]-bq[:n+1]) > 1.e-10, axis=1))
    # Evaluate the same physical segment. Avoid scoring path difference simply
    # because one trajectory stopped or entered the reaching phase earlier.
    origin = config['arm_profile']
    if origin in ('outboard_pregrasp', 'inboard_pregrasp'):
        start, other = (r['entry']['tick'] if r['entry'] else len(x)
                        for r, x in ((result, arm), (base, barm)))
        size = min(300, len(arm)-start, len(barm)-other)
    else:
        start = other = 0
        size = min(311, n)
    comparison = dict(reference=ref.name, steps_common=n, path_ticks=size,
                      first_diff_command_tick=first(np.any(a[:n] != u[:n], axis=1)),
                      first_diff_arm_tick=j0, first_diff_arm_measured_tick=j1,
                      first_diff_state_tick=state_first,
                      max_command_diff=float(abs(u[:n, 2:8]-a[:n, 2:8]).max()))
    changed = False
    if size >= 2:
        left, right = slice(start, start+size), slice(other, other+size)
        err = arm[left]-barm[right]
        pos = (tip(q[left])-tip(bq[right]))*1000.
        comparison.update(rms_time_rad=float(np.sqrt(np.mean(err**2))),
                          rms_progress_rad=float(np.sqrt(np.mean((progress(arm[left])-progress(barm[right]))**2))),
                          tcp_world_max_mm=float(np.linalg.norm(pos, axis=1).max()),
                          tcp_world_median_dz_mm=float(np.median(pos[160:236, 2])) if size>=236 else None)
        changed = bool(j0 is not None and j1 is not None and comparison['rms_progress_rad'] > 1.e-4)
        if origin in ('low_carry', 'high_carry', *NOVEL):
            dz = comparison['tcp_world_median_dz_mm']
            changed = bool(changed and dz is not None and (dz < -1. if origin.startswith('low') else dz > 1.))
    lo, hi = _plant['limits'].T
    margin = float(np.minimum(arm-lo, hi-arm).min())
    stats = dict(margin_min_rad=margin,
                 saturation_fraction=np.mean(abs(sig[:, 19:26]) >= _plant['saturation'], axis=0),
                 joint_abs_accel_p95=np.quantile(abs(np.diff(s[:, 39:45].astype(float), axis=0)*50), .95, axis=0)
                 if len(s)>1 else None,
                 visible_fraction=float(trace['exposure'][:, 3].mean()))
    factor = bool((f != 1.6 or b != .30) and
                  (origin != 'reference' or state_first is not None))
    return dict(measured=comparison, execution=stats,
                arm_verified=(changed and margin>=0.) if origin != 'reference' else None,
                factor_verified=factor, realized=dict(frictionloss_Nm=f, damping_Nms_rad=b),
                reached_loaded=bool(np.any(sig[:, 0]==4)))
