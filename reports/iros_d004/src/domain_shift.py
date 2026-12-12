"""D004 held-out action development. Only the CSV 'within' conditions are used.

The scheduler can import ready(done). This module performs no dispatch or writes.
For an independent check, run python -B "$R/src/domain_shift.py" after env.sh.
"""
import os
import json
from pathlib import Path

TASKS = ('pull25', 'pull15', 'push25', 'push15')
SINGLE = ('low_carry', 'high_carry', 'outboard_pregrasp', 'inboard_pregrasp',
          'wrist_lead', 'elbow_first')
NEEDS = {'wrist_lead': ('wrist_lead',),
         'low_outboard_brake': ('low_carry', 'outboard_pregrasp'),
         'high_inboard_ramp': ('high_carry', 'inboard_pregrasp')}
VARIANTS = ('nominal', 'mix_mid_reference', *('mix_mid_'+x for x in NEEDS))
TRAIN = 'domain-train-{}-00-'
SHIFT = 'domain-shift_dev-{}-00-'
EXPECTED = tuple(SHIFT.format(t)+v for t in TASKS for v in VARIANTS)
assert len(EXPECTED) == len(set(EXPECTED)) == 20


def verified(row):
    return bool(row and row['physics_steps'] > 0 and not row['oracle'] and
                row['hidden_invariance'] == row['decisions'] and row['trace'])


def qualification(done):
    nominal = [f'domain-{part}-{task}-00-nominal' for part in ('train', 'dev') for task in TASKS]
    if not all(verified(done.get(k)) for k in nominal):
        return False
    assert len({done[k]['root'] for k in nominal}) == 8
    assert len({done[k]['partition'] for k in nominal}) == 1
    pilot = TRAIN.format('pull25')
    for cond, field in [('friction','factor_verified'), ('damping','factor_verified'),
                        ('low_carry','arm_verified'), ('high_carry','arm_verified')]:
        row = done.get(pilot+cond)
        if not verified(row) or not row[field]:
            return False
        assert row['config']['reference_trace'] == done[pilot+'nominal']['trace']
    return True


def arm_gaps(done, task, profile):
    head = TRAIN.format(task)
    gaps = {}
    for single in NEEDS[profile]:
        row = done.get(head+single)
        if not verified(row):
            gaps[single] = 'pending'
            continue
        assert row['root'] == done[head+'nominal']['root']
        assert row['config']['reference_trace'] == done[head+'nominal']['trace']
        m = row['measured']
        if not row['arm_verified'] or m['first_diff_arm_tick'] is None or m['first_diff_arm_measured_tick'] is None:
            gaps[single] = 'unverified_path'
        elif row['execution']['margin_min_rad'] < 0. or row['detail']['additive_clips']:
            gaps[single] = 'limit_or_clip'
    return gaps


def ready(done):
    """Yield eligible, incomplete keys. The external single writer removes in-flight keys.

    An outcome failure alone does not exclude its root. Each novel combination
    needs the corresponding action components to have physically moved on the
    same task in training. The independent shift root never trains a model.
    """
    if not qualification(done):
        return
    for task in TASKS:
        key = SHIFT.format(task)+'nominal'
        if key not in done:
            yield key
    for task in TASKS:
        head = SHIFT.format(task)
        base = done.get(head+'nominal')
        if not verified(base):
            continue
        assert base['split']=='shift_dev' and base['task']==task
        assert base['partition']==done[TRAIN.format(task)+'nominal']['partition']
        assert base['root'] not in {r.get('root') for k,r in done.items()
                                   if k.startswith(('domain-train-', 'domain-dev-', 'domain-calibration-'))}
        ref = done.get(head+'mix_mid_reference')
        if ref is None:
            yield head+'mix_mid_reference'
        elif verified(ref):
            assert ref['root']==base['root'] and ref['config']['reference_trace']==base['trace']
            for profile in NEEDS:
                name = head+'mix_mid_'+profile
                if name not in done and not arm_gaps(done, task, profile):
                    yield name
    for profile in SINGLE:
        for task in TASKS:
            key = TRAIN.format(task)+profile
            if key not in done:
                yield key


def components(run, result, reference):
    import numpy as np
    from domain_audit import model, tcp_z, rms, normpath
    cfg, side = result['config'], result['task'][:-2]
    arm = cfg['arm_profile']
    assert cfg['reference_trace']==reference['trace']
    assert cfg['delay_substeps']==0 and cfg['csv_shift']=='within'
    assert cfg['heldout_action'] == (arm in ('low_outboard_brake','high_inboard_ramp'))
    assert not cfg['heldout_action'] or result['split']=='shift_dev'
    if arm == 'reference':
        return dict(changed_state=result['measured']['first_diff_state_tick'] is not None,
                    factor_verified=result['factor_verified'])
    def arrays(r):
        with np.load(run/'jobs'/r['key']/'trace.npz', allow_pickle=False) as f:
            return [f[x] for x in ('sensor', 'applied', 'qpos', 'qvel', 'aux')]
    a,u,q,v,t = arrays(result)
    b,w,z,l,h = arrays(reference)
    n = min(len(a),len(b))
    stats, observed = {}, {}
    if arm in ('low_carry','high_carry','low_outboard_brake','high_inboard_ramp'):
        if n >= 311:
            m = model(run,side)
            diff = np.fromiter(tcp_z(m,q[160:236]),float)-np.fromiter(tcp_z(m,z[160:236]),float)
            height = float(1000*np.median(diff))
            assert abs(height-result['measured']['tcp_world_median_dz_mm'])<1.e-8
            stats['dz_mm'] = height
            observed['carry'] = height < -1. if arm.startswith('low') else height > 1.
        else:
            observed['carry'] = False
    if arm in ('outboard_pregrasp','inboard_pregrasp','low_outboard_brake','high_inboard_ramp'):
        i,j = ((x['entry'] or {}).get('tick') for x in (result,reference))
        observed['pregrasp'] = False
        if i is not None and j is not None and min(len(a)-i,len(b)-j)>=185:
            signed = (1 if side=='push' else -1)*(1 if 'outboard' in arm else -1)
            da = float(signed*np.median(u[i+135:i+180,2] - w[j+135:j+180,2]))
            dq = float(signed*np.median(a[i+135:i+180,16] - b[j+135:j+180,16]))
            stats.update(pregrasp_signed_J1_target_delta=da, pregrasp_signed_J1_rad=dq)
            observed['pregrasp'] = da>1.e-4 and dq>1.e-3
    if arm in ('wrist_lead','elbow_first'):
        j = slice(3,6) if arm=='wrist_lead' else slice(0,3)
        observed['retiming'] = False
        if n>=101:
            da = rms((u[:101,2:8]-w[:101,2:8])[:,j])
            dq = rms((a[:101,16:22]-b[:101,16:22])[:,j])
            pg = rms(normpath(a[:101,16:22].astype(float))-normpath(b[:101,16:22].astype(float)))
            stats.update(retimed_target_rms=da, retimed_rms_rad=dq, retimed_progress_rms_rad=pg)
            observed['retiming'] = da>1.e-4 and dq>1.e-4 and pg>1.e-4
    if arm == 'low_outboard_brake':
        observed['base_slowing'] = False
        if n>=331:
            p = slice(285,331)
            du = float(np.mean(w[p,0]-u[p,0]))
            dv = float(np.mean(np.linalg.norm(l[p,:2],axis=1)-np.linalg.norm(v[p,:2],axis=1)))
            stats.update(delta_target_vx_m_s=du, delta_speed_m_s=dv)
            observed['base_slowing'] = du>1.e-4 and dv>1.e-4
    if arm == 'high_inboard_ramp':
        assert abs(cfg['K_parameters'][side][2]-.9*reference['config']['K_parameters'][side][2])<1.e-9
        i,j = result['sw'], reference['sw']
        observed['opening_ramp'] = False
        if i is not None and j is not None:
            size = min(len(a)-i,len(b)-j,150)
            if size>35:
                dt = float(np.max(abs(t[i:i+size,0]-h[j:j+size,0])))
                du = rms(u[i+30:i+size,2:8]-w[j+30:j+size,2:8])
                dq = rms(a[i+30:i+size,16:22]-b[j+30:j+size,16:22])
                stats.update(max_ref_time_delta_ticks=dt, opening_target_rms=du, opening_rms_rad=dq)
                observed['opening_ramp'] = dt>1.e-3 and du>1.e-5 and dq>1.e-5
    return dict(measurements=stats, components=observed, all_measured=bool(observed) and all(observed.values()))


def audit(run):
    from domain_audit import audit as all_receipts, load
    data = all_receipts(run)
    rows = {r['job']:r for r in data['rows']}
    done = {k:load(run/'jobs'/k/'result.json') for k in rows}
    out = []
    for k in EXPECTED:
        if k not in done:
            continue
        row = dict(rows[k])
        if row['variant']!='nominal':
            ref = done[row['reference']]
            if row['arm']!='reference':
                assert not arm_gaps(done,row['task'],row['arm'])
                assert ref['variant']=='mix_mid_reference'
            row['verification'] = components(run, done[k], ref)
        out.append(row)
    eligibility = {}
    for task in TASKS:
        eligibility[task] = {p:arm_gaps(done,task,p) for p in NEEDS}
    return dict(read_only=True, training_updates=0, physics_steps=0, planned=list(EXPECTED),
                completed=len(out), source_steps=sum(r['steps'] for r in out),
                root_count=len({r['physical'] for r in out}), rows=out,
                prerequisites=eligibility, available=list(ready(done)),
                missing=[k for k in EXPECTED if k not in done],
                scope='Four independent shift_dev roots, within coefficients only. Five conditions per root including nominal. No geometry or camera shift. Measured changes are relative to the same-root reference and do not identify a causal contribution per component.')


if __name__ == '__main__':
    print(json.dumps(audit(Path(os.environ['R'])), sort_keys=True, allow_nan=False))
