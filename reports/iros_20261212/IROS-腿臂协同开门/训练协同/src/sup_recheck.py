"""Reissue no jobs. Replay only SUP1's post-veto command rule from its inputs.

Use the static arm kinematic chain, recorded encoder angles, frozen estimator
outputs and the logged free/tracking proxy bits. Raw masks and full pre-reach
estimation are outside the scope of this check.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from sup_audit import read,digest
from sup_core import Adapter, Sample, pack


def replay(ctrl,row,x,angles,applied):
    """Fixed observations and receipt feedback only. No phases or scores."""
    t = row['first_trigger']
    if t is None or row['variant']=='raw':
        return dict(checked=0)
    start = row['first_armed']
    assert 0<start<t
    ctrl.arm_start(applied[start-1])
    for u in applied[start:t]:
        ctrl.armed_step(u)
    checks = []
    for k,a in enumerate(x):
        stamp = int(a[1]) if a[1]>=0 else None
        if stamp is not None:
            ctrl.last_image = stamp
        xy,yaw = a[3:5], float(np.arctan2(a[5],a[6]))
        ctrl.approach = ctrl.approach+1 if a[2] and np.linalg.norm(xy)<.010 and abs(yaw)<np.deg2rad(1) else 0
        ctrl.passed_origin |= ctrl.approach>=3
        if k<t:
            continue
        s = Sample(k,stamp,bool(a[2]),float(a[14]),float(a[15]),xy,yaw,a[7:10],
                   float(a[12]),float(a[13]),angles[k,:6],float(max(abs(angles[k,6:]))),
                   bool(a[16]),bool(a[17]),pack(applied[k-1]))
        if k==t:
            ctrl.start(s)
        if ctrl.resumed:
            break
        cmd = np.asarray(ctrl.branch(s),'f')
        assert np.array_equal(cmd,applied[k]), ('applied command divergence',row['key'],k)
        assert ctrl.h.state.value==int(a[18]), ('supervisor state divergence',row['key'],k)
        checks.append(k)
    assert checks and checks[0]==t
    return dict(checked=len(checks),first=t,last=checks[-1],through_acceptance=ctrl.resumed)


def main(folder,partial):
    from scripts.mm10 import runtime10 as rt
    from scripts.mm10.learning10 import FK
    from learning.b0.physics import ActionMap
    src = Path(__file__).resolve().parent
    plan = read(folder/'plan.json')
    for name in ('handoff_supervisor.py','sup_core.py'):
        assert digest(src/name)==plan['src'][name]
    results,models = {},{}
    for i,scene in enumerate(plan['scenes']):
        side = scene['side']
        if side not in models:
            assert digest(rt.OLD9/f'B/native-models/{side}.mjb')==plan['models'][side]
            fk = FK(side)
            models[side] = (fk,ActionMap(fk.m))
        fk,mp = models[side]
        for variant in plan['variants']:
            key = f'{i:03}-{variant}'
            d = folder/key
            if partial and not (d/'result.json').exists():
                continue
            r = read(d/'result.json')
            assert r['key']==key and r['plan']==digest(folder/'plan.json')
            assert r['trace']==digest(d/'trace.npz')
            with np.load(d/'trace.npz',allow_pickle=False) as f:
                # Retain only the six arm encoder channels. All other qpos/qvel
                # fields and all scoring channels are excluded before replay.
                q = f['qpos'][:-1,mp.q[16:22]].astype('f')
                v = f['qvel'][:-1,mp.dof[16:22]].astype('f')
                x,u = f['sensor'],f['applied']
            adapter = Adapter(variant,mp.offset,mp.scale,None,lambda arm:fk.pose(arm)[0])
            results[key] = replay(adapter,r,x,np.c_[q,v],u)
    print(json.dumps(dict(physics_steps=0,checks=sum(z['checked'] for z in results.values()),
                          jobs=results,scope='first trigger through acceptance or terminal. Recorded free and tracking proxies.')))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--partial',action='store_true')
    opts = parser.parse_args()
    main(opts.folder,opts.partial)
