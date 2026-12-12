"""Read-only audit of sealed D004 domain receipts. Print JSON, never launch physics.

After sourcing the D004 environment: python -B "$R/src/domain_audit.py"
Use --compact to retain aggregates and omit the row-by-row breakdown.
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def first(mask):
    where = np.flatnonzero(mask)
    return int(where[0]) if where.size else None


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def normpath(q):
    dist = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.cumsum(np.r_[0., dist])
    return np.column_stack([np.interp(np.linspace(0., s[-1], 129), s, x) for x in q.T])


@lru_cache(None)
def model(run, side):
    native = run.parent/'mm09-20261210'
    path = native/'B/native-models'/(side+'.mjb')
    assert sha(path) == load(native/'lock.json')['models'][side]
    return mj.MjModel.from_binary_path(str(path))


def tcp_z(m, q):
    # Kinematics only. Use the scoring site's true world elevation after rollout.
    d, i = mj.MjData(m), m.site('p4_grasp').id
    for pose in q:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        yield d.site_xpos[i, 2]


def verify(run, receipt, csv_rows, decision, design, partitions):
    d = run/'jobs'/receipt['job']
    assert receipt['result_sha'] == sha(d/'result.json')
    assert receipt['issued_sha'] == sha(d/'issued.json')
    r, issued = load(d/'result.json'), load(d/'issued.json')
    assert r['plan'] == sha(d/'domain_plan.json')
    p = load(d/'domain_plan.json')
    assert receipt['trace'] == r['trace'] == sha(d/'trace.npz')
    assert issued['decision'] == p['decision_sha'] == decision and p['csv_sha'] == design
    assert p['worker_sha'] == issued['source']['domain_run.py']
    assert p['jobs'][d.name] == r['job'] and p['config'] == r['config']
    tag, cfg, arm = r['design_root'], p['config'], p['config']['arm_profile']
    if r['variant'] != 'nominal':
        assert cfg['variant_sha'] == issued['source']['domain_variants.py']
    scene = p['scenes'][tag]
    assert scene['side']+str(scene['goal']) == r['task']
    assert r['root'] == receipt['root'] == p['partitions'][tag] == key(
        [scene['side'], scene['goal'], scene['perturbation']])
    assert p['partitions'] == partitions and key(partitions) == p['partition'] == r['partition']
    split, task, ix = tag.rsplit('_', 2)
    assert r['split'] == split and r['task'] == task
    assert d.name == r['key'] == issued['job'] == f"domain-{split}-{task}-{ix}-{r['variant']}"
    assert not r['oracle'] and not r['training_updates'] and r['hidden_invariance'] == r['decisions']
    assert not cfg['csv_condition']
    factors = cfg['applied_factors']
    if cfg['stage'] != 'nominal':
        row_arm = arm if cfg['stage']=='mixed_subset' else 'reference'
        row = csv_rows[tag, cfg['csv_load'], row_arm]
        assert all(float(row[a]) == v for a, v in factors.items())
        assert cfg['frictionloss_Nm'] == r['realized']['frictionloss_Nm'] == factors.get('frictionloss_Nm', 1.6)
        assert cfg['damping_Nms_rad'] == r['realized']['damping_Nms_rad'] == factors.get('damping_Nms_rad', .3)
    with np.load(d/'trace.npz', allow_pickle=False) as x:
        q, u, s, g, ctrl = (x[k] for k in ('qpos','applied','sensor','signals','control'))
        assert all(np.isfinite(a).all() for a in (q, u, s, g, ctrl))
        assert len(x['image_sha']) == len(x['exposure']) == r['frames']
    assert len(g) == receipt['physics_steps'] == r['physics_steps'] == r['steps']
    assert len(s) == len(u) == len(ctrl) == len(q)-1 == (len(g)+9)//10
    assert np.array_equal(s[1:, 68:75], u[:-1, 2:])
    assert np.array_equal(ctrl[:, -9:].astype('f'), u.astype('f'))
    assert np.array_equal(ctrl[:, 0], np.arange(len(ctrl)))
    assert (r['events'] == 12 and not r['failure']) == r['full'] == receipt['full']
    permit = first(ctrl[:, 7] > 0)
    assert permit == (r['entry'] or {}).get('tick')
    settle = r['event_log'][1]['end_step'] if r['events']>=2 else None
    early = permit is not None and (settle is None or 10*permit < settle)
    if permit is not None:
        assert early == r['entry']['early']
    m = model(run, scene['side'])
    joints = [m.joint('piper_joint'+str(i)) for i in range(1, 7)]
    limits = np.array([j.range for j in joints])
    armq = s[:, 16:22].astype(float)
    assert np.max(abs(armq-q[:-1, [j.qposadr.item() for j in joints]])) < 3.e-7
    margin = float(np.min(np.minimum(armq-limits[:,0], limits[:,1]-armq)))
    active = np.isin(g[:, 0], [4, 5])
    first_support = first(g[:, 17] > 0)
    initial = len(g) if first_support is None else first_support
    subsequent = int(np.sum(g[initial:, 17]==0))
    out = dict(job=d.name, split=split, root=tag, physical=r['root'], task=task, variant=r['variant'],
               trace=r['trace'], stage=cfg['stage'], arm=arm, factors=factors,
               steps=len(g), events=r['events'], full=r['full'], failure=r['failure'],
               permit_tick=permit, E2_step=settle, early=early,
               E2_minus_permit_ms=None if permit is None or settle is None else 2*(settle-10*permit),
               unsupported_steps=int(np.sum(g[:, 17] == 0)), loaded_steps=int(np.sum(active)),
               initial_unsupported_steps=initial, subsequent_unsupported_steps=subsequent,
               loaded_unsupported_steps=int(np.sum(g[active,17]==0)),
               margin_rad=margin, peak_N=float(g[:, 1].max()), loaded_end_tangent_mm=(
                   float(g[active, 8][-1]*1000.) if active.any() else None))
    if cfg['stage']=='nominal':
        return out
    ref = d.parent/(d.name.rsplit('-', 1)[0]+'-'+cfg['reference'])
    base = load(ref/'result.json')
    assert base['root'] == r['root'] and base['trace'] == cfg['reference_trace'] == sha(ref/'trace.npz')
    if arm != 'reference':
        for k in ('frictionloss_Nm', 'damping_Nms_rad'):
            assert base['config'][k] == cfg[k]
    with np.load(ref/'trace.npz', allow_pickle=False) as x:
        qb, ub, sb = x['qpos'], x['applied'], x['sensor'][:, 16:22].astype(float)
        support = x['signals'][:,17]
    ref_first = first(support>0)
    ref_initial = len(support) if ref_first is None else ref_first
    ref_subsequent = int(np.sum(support[ref_initial:]==0))
    assert np.array_equal(qb[0], q[0])
    n = min(len(u), len(ub))
    cmd = first(np.any(u[:n,2:8] != ub[:n,2:8], axis=1))
    actual = first(np.any(abs(armq[:n]-sb[:n])>1.e-6, axis=1))
    state = first(np.any(abs(q[:n+1]-qb[:n+1])>1.e-10, axis=1))
    assert cmd == r['measured']['first_diff_arm_tick']
    assert actual == r['measured']['first_diff_arm_measured_tick']
    assert state == r['measured']['first_diff_state_tick']
    assert abs(r['execution']['margin_min_rad']-margin)<1.e-8
    out.update(reference=ref.name, changed_cmd=cmd, changed_arm=actual, changed_state=state,
               early_added=bool(early and not (base['entry'] or {}).get('early')),
               supported_regressed=bool(initial>ref_initial or subsequent>ref_subsequent),
               event_gain=int(r['full'])-int(base['full']))
    if arm in ('low_carry', 'high_carry') and n >= 311:
        z = np.fromiter(tcp_z(m, q[160:236]), float)-np.fromiter(tcp_z(m, qb[160:236]), float)
        dz = float(np.median(z)*1000.)
        prog = rms(normpath(armq[:311])-normpath(sb[:311]))
        assert abs(dz-r['measured']['tcp_world_median_dz_mm']) < 1.e-8
        assert abs(prog-r['measured']['rms_progress_rad']) < 1.e-8
        ok = bool(cmd is not None and actual is not None and margin>=0 and prog>1.e-4 and
                  (dz<-1. if arm=='low_carry' else dz>1.))
        assert ok == r['arm_verified']
        out.update(arm_verified=ok, dz_mm=dz, progress_rms_rad=prog,
                   time_rms_rad=rms(armq[:311]-sb[:311]))
    return out


def audit(run):
    assert __debug__
    design = run/'src/domain_design.csv'
    with design.open(encoding='utf8', newline='') as f:
        table = {(x['root'], x['load'], x['arm_profile']): x for x in csv.DictReader(f)
                 if x['shift']=='within'}
    sealed = sorted((run/'receipts').glob('domain-*.json'))
    assert sealed
    plan = load(run/'jobs'/sealed[0].stem/'domain_plan.json')
    partitions = plan['partitions']
    assert len(partitions) == len(set(partitions.values())) == 80
    assert set(partitions) == {k[0] for k in table}
    decision = sha(run/'src/decision.json')
    assert sha(design) == plan['csv_sha'] == load(run/'src/decision.json')['domain']['csv_sha256']
    rows = [verify(run, load(p), table, decision, plan['csv_sha'], partitions) for p in sealed]
    groups, trace = defaultdict(list), defaultdict(list)
    for r in rows:
        groups[r['split']+'/'+r['stage']+'/'+r['arm']].append(r)
        trace[r['trace']].append(r['job'])
    def summary(g):
        dz = [x['dz_mm'] for x in g if 'dz_mm' in x]
        return dict(episodes=len(g), roots=len(set(x['physical'] for x in g)),
                    steps=sum(x['steps'] for x in g), E12=sum(x['full'] for x in g),
                    early=sum(x['early'] for x in g),
                    max_initial_unsupported_steps=max(x['initial_unsupported_steps'] for x in g),
                    subsequent_unsupported_steps=sum(x['subsequent_unsupported_steps'] for x in g),
                    loaded_unsupported_steps=sum(x['loaded_unsupported_steps'] for x in g),
                    measured_carry=sum(x.get('arm_verified', False) for x in g),
                    carry_dz_mm=[min(dz), max(dz)] if dz else None,
                    first_failures=dict(Counter(x['failure'] for x in g if x['failure'])))
    labels = {r['job']: r for r in rows}
    factorial = []
    for r in rows:
        if r['stage']!='mixed_subset' or r['arm'] not in ('low_carry', 'high_carry'):
            continue
        prefix = r['job'].rsplit('-', 1)[0]+'-'
        cells = [labels.get(k) for k in [prefix+'nominal', prefix+r['arm'], r['reference'], r['job']]]
        if not all(cells):
            continue
        assert len({x['physical'] for x in cells}) == 1
        assert cells[1]['factors']['carry_scale'] == cells[3]['factors']['carry_scale']
        factorial.append(dict(mixed=r['job'], E12=[x['full'] for x in cells],
                              early=[x['early'] for x in cells],
                              carry_verified=bool(cells[1].get('arm_verified') and cells[3].get('arm_verified'))))
    result = dict(read_only=True, physics_steps=0, training_updates=0,
                  source_steps=sum(r['steps'] for r in rows), checked=len(rows),
                  verified_partition=key(partitions), independent_roots=len(set(r['physical'] for r in rows)),
                  applied_fields=sorted(set(k for r in rows for k in r['factors'])),
                  full_csv_conditions=0, groups={k:summary(v) for k,v in groups.items()},
                  repeated_traces=[g for g in trace.values() if len(g)>1],
                  early_permit_ms={r['job']:r['E2_minus_permit_ms'] for r in rows if r['early']},
                  complete_matched_cells=len(factorial), factorial_order=['nominal','arm','environment','both'],
                  scope='Sealed receipts only. State and arm changes recomputed. Dynamics parameters checked against program receipts, no new simulation. Factorial rows share roots and controls.')
    if '--compact' not in sys.argv:
        result.update(rows=rows, factorial=factorial)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(os.environ['R'])), allow_nan=False, sort_keys=True))
