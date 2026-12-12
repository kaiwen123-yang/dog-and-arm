"""Independent D005 longitudinal speed envelope. The v1 negative result is retained."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

import body_run as v1
from learn import read, put, seal, now, rt

S = Path(__file__).resolve().parent
SPEEDS = {'v08':.008, 'v10':.010, 'v12':.012, 'c08':.008}
KEYS = [f'body2_{s}_{m}' for s in v1.SIDE for m in SPEEDS]
PROTOCOL = dict(v1.PROTOCOL, pulses=[[100,130,170,200],[200,230,270,300]],
                readout=[[140,170],[240,270]], integrated_s=1.4,
                criterion='same 0.50 to 1.50 per-polarity gain rule; v2 shorter pulse to keep 12 mm/s inside the station',
                nominal_radius_m=.096, matched_idle='D005 body v1 idle same side and 2 s prefix')


def spec(side,kind):
    limits=v1.LIMIT.copy()
    limits[0]=SPEEDS[kind]
    return dict(PROTOCOL, side=side,kind=kind,command_limits=limits.tolist(),
                mode='combined' if kind=='c08' else 'vx',worker=rt.sha(__file__),
                module=rt.sha(S/'body_control.py'),parent=rt.sha(S/'body_run.py'))


def wheel_measure(z,protocol):
    a=z['low16'][:,12:16]*z['scale'][12:16]
    g=z['observed']
    cmd=z['requested']
    axis=protocol['mode']=='vx'
    rates=[]
    for start,end in protocol['readout']:
        if len(a)<end or len(g)<10*end:
            continue
        request=a[start:end]
        physical=g[10*start:10*end,31:35]
        effort=g[10*start:10*end,63:67]
        expected=cmd[start:end,0]/protocol['nominal_radius_m']
        residual=np.max(abs(request-expected[:,None]))
        rates.append(dict(vx_m_s=float(cmd[start,0]),target_rad_s=request.mean(axis=0).tolist(),
                          actual_rad_s=physical.mean(axis=0).tolist(),effort_Nm=effort.mean(axis=0).tolist(),
                          target_max_err_rad_s=float(residual) if axis else None,
                          ratio=float(physical.mean()/expected.mean())))
    if axis:
        assert all(x['target_max_err_rad_s']<1.e-6 for x in rates)
    return rates


def check(d,r,protocol):
    limits=np.asarray(protocol['command_limits'])
    with patch.object(v1,'LIMIT',limits),patch.object(v1,'PROTOCOL',protocol):
        scored=v1.score(d,r)
        with np.load(d/'trace.npz',allow_pickle=False) as z:
            scored['wheel_plateaus']=wheel_measure(z,protocol)
    return scored


def execute(d,side,kind):
    p=spec(side,kind)
    idle=d.parent/f'body_{side}_idle'
    base=read(idle/'result.json')
    assert rt.sha(idle/'trace.npz')==base['trace'] and base['qualified']
    p.update(idle=base['trace'],decision_sha=rt.sha(S/'decision.json'))
    seal(d/'body2_plan.json',p)
    with patch.object(v1,'LIMIT',np.asarray(p['command_limits'])),patch.object(v1,'PROTOCOL',p):
        r=v1.collect(d,side,p['mode'])
    r.update(check(d,r,p),plan2=rt.sha(d/'body2_plan.json'),kind=kind)
    return r


def gate(d):
    rows={}
    low={}
    for side in v1.SIDE:
        p=d.parent/f'body_{side}_vx'
        r=read(p/'result.json')
        assert r['trace']==rt.sha(p/'trace.npz')
        with np.load(p/'trace.npz',allow_pickle=False) as z:
            rates=wheel_measure(z,dict(v1.PROTOCOL,mode='vx',nominal_radius_m=.096))
        low[side]=dict(qualified=r['qualified'],tracking=r['tracked'],wheel_plateaus=rates)
    for key in KEYS:
        p=d.parent/key
        r=read(p/'result.json')
        assert r['trace']==rt.sha(p/'trace.npz') and r['plan']==rt.sha(p/'body_plan.json')
        assert r['plan2']==rt.sha(p/'body2_plan.json')
        protocol=read(p/'body2_plan.json')
        assert all(protocol[k]==value for k,value in spec(r['side'],r['kind']).items())
        s=check(p,r,protocol)
        assert all(r[k]==value for k,value in s.items())
        rows[key]=s
    good={m:all(rows[f'body2_{side}_{m}']['qualified'] for side in v1.SIDE) for m in SPEEDS}
    valid=[SPEEDS[k] for k in ('v08','v10','v12') if good[k]]
    return dict(physics_steps=0,training_updates=0,modes=good,eligible_vx_m_s=valid,
                qualified=bool(good['v08'] and good['c08']),vx_qualified=bool(valid),
                min_verified_vx_m_s=min(valid) if valid else None,
                lower_probe=low,checks=rows,
                qualification='Both 8 mm/s single and combined pass on both sides. Other amplitudes only where explicitly tested.',
                scope='No-contact response with constant home arm. Four wheel targets checked before attributing low speed loss. The 4 mm/s profile has a different duration. No inference of continuous dead-zone boundaries.')


def main(key,d):
    dec=read(S/'decision.json')
    assert __debug__ and d.name==key and not (d/'result.json').exists()
    assert dec['decision_id']=='IROS-D005' and dec['allow_new_dispatch'] and dec['allow_new_physical_jobs']
    assert dec['allowed_simulation_only'] and not dec['real_hardware'] and not dec['formal_tests']
    assert dec['source_commit']==v1.native.rev and not os.environ['CUDA_VISIBLE_DEVICES']
    if key=='body2_gate':
        r=gate(d)
    else:
        assert key in KEYS
        _,side,kind=key.split('_')
        r=execute(d,side,kind)
    put(d/'result.json',dict(r,key=key,at=now(),pid=os.getpid(),decision_sha=rt.sha(S/'decision.json')))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
