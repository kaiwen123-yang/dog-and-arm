"""Frozen, development-only native inputs. No dispatch or integration."""
import hashlib
import os
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import stage as st
from compare import read, sha, raw
from abc_run import baseline

F = Path(os.environ['F']).resolve()
R = Path(os.environ['R']).resolve()


def fresh(index):
    from domain_run import split_roots
    assert 0<=index<4096
    domain, _, _ = split_roots(R/'src/domain_design.csv')
    used = set(st.known()) | set(map(st.fingerprint,domain.values()))
    for key in ('geo1','geo2','sup2'):
        scenes = read(st.T/key/'plan.json')['scenes']
        used.update(map(st.fingerprint,scenes.values() if isinstance(scenes,dict) else scenes))
    for root in (st.V,st.W):
        for path in root.glob('*/scenes.json'):
            used.update(map(st.fingerprint,read(path).values()))
    prior = R/'jobs/abc_gate/result.json'
    if prior.exists(): used.update(map(st.fingerprint,read(prior).get('scenes',[])))
    return st.fresh('d005-native',dict(dev=index+1),used)['dev-%03d'%index]


def source(key):
    dec = read(F/'src/decision.json')
    assert __debug__ and dec['decision_id']=='IROS-D005' and dec['allow_new_physical_jobs']
    assert dec['allowed_simulation_only'] and not dec['formal_tests'] and not dec['real_hardware']
    assert dec['source_commit']==st.rev and not os.environ['CUDA_VISIBLE_DEVICES']
    assert sha(R/'src/decision.json') == dec['previous_sha256']
    assert sha(R/'src/panel.json') == read(R/'src/decision.json')['abc']['k_table_sha256']
    assert sha(st.V/'verified.json')=='ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909'
    assert all(sha(st.V/'src'/p)==h for p,h in read(st.V/'verified.json')['sources'].items())
    base = read(st.V/'reg1/plan.json')
    assert base['mm10']==st.rt.source() and sha(st.V/'reg1/plan.json')==read(st.V/'verified.json')['panels']['reg1']['plan']
    reference = None
    arm, scale, damping = 'reference',1.,.3
    if type(key) is int:
        assert 0<=key<12
        scene, job, reference = baseline(key)
        params = {k:job[k] for k in ('pull','push')}
        friction = st.LEVELS[job['load']]
    elif isinstance(key,str):
        assert re.fullmatch(r'domain-[a-z0-9_-]+',key)
        reference = R/'jobs'/key
        receipt = read(R/'receipts'/(key+'.json'))
        assert sha(reference/'result.json')==receipt['result_sha']
        result = read(reference/'result.json')
        assert sha(reference/'domain_plan.json')==result['plan']
        plan = read(reference/'domain_plan.json')
        assert plan['decision_sha']==dec['previous_sha256']
        job = plan['jobs'][key]
        scene = plan['scenes'][job['scene']]
        cfg = plan['config']
        assert cfg['stage'] in ('mixed_subset','single','nominal')
        assert cfg==result['config'] and plan['phase']==base['phase']
        friction,damping = cfg['frictionloss_Nm'],cfg['damping_Nms_rad']
        params = cfg.get('K_parameters',{k:job[k] for k in ('pull','push')})
        arm = cfg['arm_profile']
        scale = cfg['applied_factors'].get('carry_scale',1.)
    else:
        scene = fresh(key['index'])
        job = dict(base['jobs']['dev-000_mid_K'],load=key['load'])
        params = {k:job[k] for k in ('pull','push')}
        friction = st.LEVELS[job['load']]
    old = None
    if reference:
        old = read(reference/'result.json')
        assert sha(reference/'trace.npz')==old['trace'] and st.fingerprint(scene)==old['root']
    meta = dict(source=key, scene=scene, root=st.fingerprint(scene), task=scene['side']+str(scene['goal']),
                phase=base['phase'], load=job['load'], arm=arm, scale=scale, params=params,
                friction=friction, damping=damping, K_trace=old['trace'] if old else None,
                K_full=old['full'] if old else None, K_failure=old['failure'] if old else None,
                decision=sha(F/'src/decision.json'), K_steps=old['steps'] if old else None)
    return meta,raw(reference) if reference else None


def configure(w, meta):
    ix = st.configuration(w,meta['load'])
    w.m.dof_frictionloss[ix] = meta['friction']
    w.m.dof_damping[ix] = meta['damping']
    phase = meta['phase']
    st.phase(phase['dx'],phase['dy'])
    # The original renderer can write only to D005. Read the matching D004
    # exact-state cache when present. No cache hit can reuse an action.
    with patch.object(st,'W',F):
        st.cache(w,meta['scene'],850)
    old = R/'renders'/meta['root']
    if old.is_dir():
        sensor = w.writer.sensors
        fallback = sensor.image
        def capture(q,v):
            h = hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()
            path = old/('%d-%s.npz'%(w.tick,h))
            if not path.is_file(): return fallback(q,v)
            d = sensor.scratch
            d.qpos[:],d.qvel[:] = q,v
            st.mj.mj_forward(w.m,d)
            with np.load(path,allow_pickle=False) as a: return a['rgb'],a['z'],a['mask']
        sensor.image = capture
    return ix
