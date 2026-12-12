"""IROS-D004 native ABC worker. One immutable episode per job directory.

Use the existing depth pipeline, measured-history controller and 500 Hz judge.
No writes to the D001–D003 trees. Each process has a private Python interpreter.
"""
import os
import sys
import re
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import stage as st
import factors
from compare import sha, read, pack, checked


R = Path(os.environ['R']).resolve()
SRC = R / 'src'
JOBS = R / 'jobs'
DEC = read(SRC / 'decision.json')
ABC = DEC['abc']
K = read(SRC / 'panel.json')['K']
V = st.V
OLD = read(V / 'verified.json')
ARMS = tuple(ABC['variants'])
LOADS = ('lo', 'mid', 'hi')


def validate():
    assert __debug__ and DEC['decision_id'] == 'IROS-D004'
    assert DEC['allow_new_dispatch'] and DEC['allow_new_physical_jobs']
    assert DEC['allowed_simulation_only'] and not DEC['formal_tests'] and not DEC['real_hardware']
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and st.mj.__version__ == '3.3.0'
    assert Path(factors.__file__).resolve() == SRC / 'factors.py'
    assert sha(SRC / 'factors.py') == ABC['draft_sha256']
    assert sha(SRC / 'panel.json') == ABC['k_table_sha256']
    assert list(ARMS) == factors.ORDER and len(K) == 12
    assert sha(Path(st.__file__)) == '266497a7e44b9b6c57579809c3e2dbbda829211b8873e9d3e3b113416cc021fe'
    assert sha(V / 'verified.json') == 'ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909'
    assert sha(st.T / 'verified.json') == OLD['base'] and st.rev == DEC['source_commit']
    for p, h in OLD['sources'].items():
        assert sha(V / 'src' / p) == h, p
    for p, h in st.dec['evidence']['depth_geometry_reference_sha256'].items():
        assert sha(st.T / 'src' / p) == h, p
    assert st.rt.source() == read(V / 'reg1/plan.json')['mm10']


def baseline(index):
    k = K[index]
    origin = V / k['origin']
    parent = origin / k['key']
    book = OLD['panels'][k['origin']]
    assert sha(origin / 'plan.json') == book['plan']
    assert sha(parent / 'result.json') == book['receipt_sha'][k['key']]
    source = read(origin / 'plan.json')
    assert source['friction'] == st.LEVELS and source['phase'] == read(st.Q / 'report.json')['best']
    assert source['mm10'] == st.rt.source()
    job = source['jobs'][k['key']]
    scene = source['scenes'][job['scene']]
    ref = checked(parent, job, book['plan'])
    assert job['controller'] == 'K' and job['load'] == k['load']
    assert ref['root'] == st.fingerprint(scene) == k['root']
    assert ref['trace'] == k['trace'] and ref['task'] == k['task']
    assert ref['full'] == k['full'] and ref['cause'] == k['violations']
    assert ref['entry']['early'] == k['early']
    return scene, job, parent


def inputs(name):
    hit = re.fullmatch(r'abc_([0-9]{2})_([ABC]+)', name)
    if hit:
        index, arm = int(hit[1]), hit[2]
        assert arm in ARMS and index < 12
        scene, job, parent = baseline(index)
        gate_sha = None
    else:
        hit = re.fullmatch(r'abc_fresh_([0-9]{2})_(K|selected)', name)
        assert hit and int(hit[1]) < 24
        gate = JOBS / 'abc_gate/result.json'
        g = read(gate)
        gate_sha = sha(gate)
        assert g['selected'] in ARMS and g['decision_sha'] == sha(SRC / 'decision.json')
        ix, load_ix = divmod(int(hit[1]), 3)
        scene = g['scenes'][ix]
        job = dict(baseline(0)[1], scene='fresh-%02d' % ix, load=LOADS[load_ix])
        arm = 'K' if hit[2] == 'K' else g['selected']
        parent = None if arm == 'K' else JOBS / ('abc_fresh_%02d_K' % int(hit[1]))
        if parent:
            ref = read(parent / 'result.json')
            assert ref['job'] == job and st.fingerprint(scene) == ref['root']
            assert ref['trace'] == sha(parent / 'trace.npz')
    if arm != 'K':
        job = dict(job, controller=arm, module='factors', variant=arm)
    plan = dict(name='D004_ABC', jobs={name:job}, scenes={job['scene']:scene},
                phase=read(st.Q / 'report.json')['best'], mm10=st.rt.source(),
                files={f:sha(SRC / f) for f in ('decision.json','factors.py','panel.json','abc_run.py')},
                gate=gate_sha, source=st.rev, stage=sha(Path(st.__file__)), friction=st.LEVELS,
                comparator=sha(parent / 'trace.npz') if parent else None)
    return plan, parent


def native(d, name, plan):
    # Observe the 2 ms signal *after* the unchanged arm interpolator, before integration.
    # The second block removes actuator bias for comparison to the physical joint targets.
    original = st.mj.mj_step
    interpolate = st.arm_interp
    save = st.trace
    put = st.put
    waveform = []
    calibration = {}

    @contextmanager
    def spy(w, flag):
        mp = w.writer.mapping
        ids = mp.actuator_ids[16:22]
        calibration.update(offset=mp.offset[16:22].copy(), scale=mp.scale[16:22].copy())
        def sample(m, data, *args, **kwargs):
            if data is w.d:
                u = data.ctrl[ids]
                bias = (data.qfrc_bias[mp.dof] * mp.bias_gain)[16:22]
                waveform.append(np.concatenate((u, u-bias)))
            return original(m, data, *args, **kwargs)
        with patch.object(st.mj, 'mj_step', sample), interpolate(w, flag):
            yield

    def record(dest, **kw):
        assert len(waveform) == len(kw['signals']) and np.isfinite(waveform).all()
        save(dest, drive_2ms=np.asarray(waveform), **calibration, **kw)

    def status(dest, row):
        if dest.name == 'progress.json':
            row.update(physics_steps=row['steps'], training_updates=0)
        put(dest, row)

    # Same-scene exact-image memoization only. The original cache uses stage.W.
    with patch.object(st,'W',R), patch.object(st,'arm_interp',spy), \
         patch.object(st,'trace',record), patch.object(st,'put',status):
        return st.run(d, name, plan)


def main(name, d):
    assert d == JOBS / name and not (d / 'result.json').exists()
    validate()
    if name in ('abc_gate','abc_report'):
        import abc_gate_run
        row = abc_gate_run.evaluate(name, d)
        row.update(training_updates=0, physics_steps=0)
    else:
        plan, parent = inputs(name)
        st.seal(d / 'abc_plan.json', plan)
        p = d / 'native.json'
        if not p.exists():
            assert not (d / 'trace.npz').exists() and not (d / 'progress.json').exists()
            row = native(d, name, plan)
            row.update(key=name, trace=sha(d / 'trace.npz'), plan=sha(d / 'abc_plan.json'),
                       training_updates=0, physics_steps=row['steps'], pid=os.getpid(), at=st.now())
            pack(p, row)
        row = read(p)
        assert row['plan'] == sha(d / 'abc_plan.json') and row['trace'] == sha(d / 'trace.npz')
        import abc_check
        row['audit'] = abc_check.verify(d, parent)
        row['audit_sha'] = sha(SRC / 'abc_check.py')
    row.update(decision_sha=sha(SRC / 'decision.json'), finished=st.now())
    pack(d / 'result.json', row)
    print(name, row.get('full'), row.get('failure'), row.get('selected'), row['physics_steps'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]).resolve())
