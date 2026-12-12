"""One D004 native development episode. The dispatcher owns all admission/queue writes."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import runner as native
from learn import T, c, rt, now, put, read, seal
from native2 import fingerprint

SRC = Path(__file__).resolve().parent
V, W = (Path(os.environ[x]) for x in ('V', 'W'))
TASKS = ('pull15', 'pull25', 'push15', 'push25')


def split_roots(csv_path):
    """Bind the 80 design roots to physical scenes before any window extraction."""
    historical = set(native.known())
    sources = [c.draws(x) for x in ('train', 'engineering', 'diagnostic', 'dev')]
    sources += [read(c.OLD/'splits/train.json'),
                read(T.parent/'iros-door-transfer-20261212-01a2680e/scenes.json')]
    sources += [read(T/name/'plan.json')['scenes'] for name in ('geo1', 'geo2', 'sup2')]
    sources += [read(p) for parent in (V, W) for p in parent.glob('*/scenes.json')]
    for group in sources:
        historical.update(fingerprint(s) for s in (group.values() if isinstance(group, dict) else group))
    roots, rows, seen = {}, {}, set()
    with csv_path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            tag = row['root']
            rows.setdefault(tag, []).append(row)
            if tag in roots:
                continue
            i = TASKS.index(row['task'])
            scene = c.scene('iros-d004-' + row['environment_seed'], i)
            assert scene['side'] + str(scene['goal']) == row['task']
            fp = fingerprint(scene)
            assert fp not in historical and fp not in seen
            seen.add(fp)
            roots[tag] = scene
    assert len(seen) == 80 and sum(map(len, rows.values())) == 1920
    return roots, rows, len(historical)


def main(key, folder):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert folder.is_absolute() and not (folder/'result.json').exists()
    dec = read(SRC/'decision.json')
    assert dec['decision_id'] == 'IROS-D004' and dec['allow_new_physical_jobs']
    assert dec['allow_new_dispatch'] and dec['allowed_simulation_only'] and not dec['real_hardware']
    assert rt.sha(SRC/'domain_design.csv') == dec['domain']['csv_sha256']
    assert rt.sha(V/'verified.json') == 'ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909'
    assert rt.sha(V/'reg1/plan.json') == '2937fbaaac4aaf3c797e7884e6a49f9fa1869604c3fd960b91908d48ea657102'
    assert all(rt.sha(V/'src'/k) == h for k, h in read(V/'verified.json')['sources'].items())
    base = read(V/'reg1/plan.json')
    assert base['source'] == dec['source_commit'] and base['mm10'] == rt.source()
    prefix, split, task, index, variant = key.split('-')
    tag = '_'.join((split, task, index))
    assert prefix == 'domain'
    roots, rows, excluded = split_roots(SRC/'domain_design.csv')
    scene = roots[tag]
    job = dict(base['jobs']['dev-000_mid_K'], scene=tag)
    config = dict(stage='nominal', arm_profile='reference', applied_factors={},
                  frictionloss_Nm=1.6, damping_Nms_rad=0.3, csv_condition=False)
    if variant != 'nominal':
        import domain_variants
        config = domain_variants.install(native, job, variant, rows[tag], folder)
        config['variant_sha'] = rt.sha(domain_variants.__file__)
    plan = dict(scenes={tag: scene}, jobs={key: job}, phase=base['phase'], split=split,
                variant=variant, config=config, excluded=excluded, root=fingerprint(scene),
                partitions={k: fingerprint(v) for k, v in roots.items()},
                partition=rt.key({k: fingerprint(v) for k, v in roots.items()}),
                source=base['source'], decision_sha=rt.sha(SRC/'decision.json'),
                csv_sha=dec['domain']['csv_sha256'], worker_sha=rt.sha(__file__),
                runner_sha=rt.sha(native.__file__), K_plan=rt.sha(V/'reg1/plan.json'))
    seal(folder/'domain_plan.json', plan)

    def progress(path, state):
        put(path, dict(state, physics_steps=state['steps'], training_updates=0))

    native.put = progress
    result = native.run(folder, key, plan)
    trace_path = folder/'trace.npz'
    with np.load(trace_path, allow_pickle=False) as trace:
        s, u, sig = (trace[k] for k in ('sensor', 'applied', 'signals'))
        assert np.array_equal(s[1:, 68:75], u[:-1, 2:])
        assert len(sig) == result['steps'] and sig.shape[1] == 26
        assert len(s) == len(u) == result['decisions'] == result['hidden_invariance']
        assert len(s) == (len(sig)+9)//10 and np.isfinite(s).all()
        result.update(support_fraction=float(sig[:, 17].mean()),
                      joint_span_rad=np.ptp(s[:, 16:22], axis=0),
                      joint_abs_vel_p95=np.quantile(abs(s[:, 39:45]), .95, axis=0))
        if variant != 'nominal':
            result.update(domain_variants.measure(trace, folder, config, result))
    assert result['root'] == fingerprint(scene) and result['task'] == task
    result.update(physics_steps=result['steps'], training_updates=0, trace=rt.sha(trace_path),
                  pid=os.getpid(), at=now(), key=key, split=split, design_root=tag,
                  variant=variant, config=config, partition=plan['partition'],
                  source='D004/native/K', plan=rt.sha(folder/'domain_plan.json'))
    put(folder/'result.json', result)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
