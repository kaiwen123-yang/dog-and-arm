"""Read-only D004 audit. Run with env.sh and redirect stdout, no physics or job writes.

Recompute B from public pre-action history, and A/C from the cursor and jaw.
No imports of factors, the controller or the simulator. Inspect only sealed attempts.
"""
import os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from effort_dynamic import integrated
from effort_proxy import OFF, SCALE, tcp_jacobian


R = Path(os.environ['R'])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def smooth(x):
    z = np.clip(x,0,1)
    return 10*z**3 - 15*z**4 + 6*z**5


def first(mask):
    x = np.flatnonzero(mask)
    return int(x[0]) if len(x) else None


def rebuild_b(s, e, elapsed, cursor, finish, release):
    """s: measured p, previous commands. e: odometry registration xy and sin/cos.
    Template phase 4 starts the first interpolated command. Its preceding interval
    uses the non-interpolated solver. One tangent for all five forces at this tick.
    """
    k = np.flatnonzero((elapsed>=0) & (cursor<release))
    if not len(k):
        return np.empty(0,dtype=int),np.empty((0,4)),np.empty((0,3))
    assert k[0]>0 and (np.diff(k)==1).all()
    a, b = s[k-1], s[k]
    _, forces, _ = integrated(a[:,16:22],a[:,39:45],a[:,49:52],
                              b[:,16:22],b[:,39:45],b[:,49:52],
                              a[:,68:74],b[:,68:74],elapsed[k]>0)
    k, b = k[4:], b[4:]
    tcp = tcp_jacobian(b[:,16:22])[0]
    prev = tcp_jacobian(OFF + SCALE*b[:,68:74])[0]
    up = -b[:,46:49]
    up /= np.linalg.norm(up,axis=1)[:,None]
    heading = [1.,0,0] - up*up[:,0:1]
    heading /= np.linalg.norm(heading,axis=1)[:,None]
    level = np.stack((heading,np.cross(up,heading),up),axis=1)
    # Modified.observe runs before Regular.act updates the pose estimate.
    # Its encoder is current, its registration is the last completed 20 ms tick.
    yaw = np.pi/4 - np.arctan2(e[k-1,2],e[k-1,3])
    c, sn = np.cos(yaw),np.sin(yaw)
    rot = level.copy()
    rot[:,0] = c[:,None]*level[:,0] - sn[:,None]*level[:,1]
    rot[:,1] = sn[:,None]*level[:,0] + c[:,None]*level[:,1]
    delta = np.linalg.solve(rot[:,:2,:2].swapaxes(1,2),e[k-1,:2,None])[:,:,0]
    # Station [0.60,0.30] minus hinge [1.50,-0.425] from fixed nominal geometry.
    radius = (rot @ tcp[:,:,None])[:,:2,0]-delta+[-.90,.725]
    world_t = np.c_[-radius[:,1],radius[:,0],np.zeros(len(k))]
    world_t /= np.linalg.norm(radius,axis=1)[:,None]
    tangent = (rot.swapaxes(1,2) @ world_t[:,:,None])[:,:,0]
    tr = -np.einsum('ijk,ij->ik',np.lib.stride_tricks.sliding_window_view(forces,5,axis=0),tangent)
    force = tr.mean(1)
    trend = tr[:,-2:].mean(1)-tr[:,:2].mean(1)
    lag = ((prev-tcp)*tangent).sum(1)
    gain = np.clip((force-.75)/2.25,0,1)
    follow = np.clip((lag-.00035)/.0035,0,1)
    feedback = np.clip(gain*(.0011+.0015*follow)+.00055*np.clip(trend,-.5,.5),0,.0026)
    target = -smooth((elapsed[k]-49)/34)*smooth((finish-cursor[k])/54)*feedback
    disp = np.zeros(len(k)+1)
    for i,x in enumerate(target):
        v = disp[i] + np.clip(x-disp[i],-.00005,.00005)
        disp[i+1] = 0 if abs(v)<1e-11 else v
    return k,np.c_[disp[1:],force,trend,lag],world_t


def audit(path):
    receipt = read(path)
    d = R / 'jobs' / receipt['job']
    assert digest(d/'result.json') == receipt['result_sha']
    r = read(d/'result.json')
    assert digest(d/'trace.npz') == r['trace'] == receipt['trace']
    assert r['task'].startswith('pull')
    arm = r['job']['controller']
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        aux, c, obs, u = [f[k].astype(float) for k in ('aux','control','sensor','applied')]
    assert np.array_equal(obs[1:,68:75],u[:-1,2:])
    start = first(c[:,3]==4)
    assert start == r['sw']
    cursor = c[:,2]
    elapsed = cursor-cursor[start]
    assert np.array_equal(elapsed,aux[:,0])
    finish = r['detail']['release']-31
    decel = finish-125
    assert finish==r['detail']['finish'] and decel==r['detail']['decel']
    t = first(elapsed==10)
    stable = (.012<=obs[:,22]) & (obs[:,22]<=.035) & (abs(obs[:,45])<.04)
    armed = bool(t is not None and stable[t-4:t+1].all())
    assert r['detail']['armed_a']==armed
    clock = np.zeros(len(c))
    if 'A' in arm and armed:
        z = np.clip((elapsed-10)/95,0,1)
        clock -= 6*np.sin(np.pi*z)**2
    if 'C' in arm:
        clock += smooth((cursor-decel)/93.75)*np.maximum(0,finish-cursor)
    assert np.max(abs(clock-aux[:,1]))<1e-9
    ix = (cursor>=decel) & (cursor<=finish)
    rates = np.diff((cursor+clock)[ix])
    result = dict(key=r['key'],trace=r['trace'],full=r['full'],failure=r['failure'],
                  A_jaw_armed=armed,A_peak_lag_ticks=float(-clock.min()),
                  C_peak_advance_ticks=float(clock.max()),C_window_completed=bool(cursor[-1]>=finish),
                  C_stationary_intervals=int((abs(rates)<1e-9).sum()),
                  C_max_rate=float(rates.max()) if len(rates) else None,
                  first_applied_vs_K_ms=r['audit']['first_diff_ms'])
    if 'B' not in arm:
        assert not np.any(aux[:,2:10])
        return result
    k, expected, tangent = rebuild_b(obs[:,:75],c[:,8:12],elapsed,cursor,finish,r['detail']['release'])
    err = abs(expected-aux[k,2:6]).max(axis=0)
    assert err[0]<1e-9 and err[1]<1e-6 and err[2]<1e-6 and err[3]<1e-9,err
    enable = first(expected[:,0]!=0)
    shift = aux[k,7:10]
    assert np.max(abs(np.linalg.norm(shift,axis=1)-abs(expected[:,0])))<1e-9
    projection = (shift*tangent).sum(1)
    assert np.all(projection<=1e-9)
    nz = abs(expected[:,0])>1e-9
    result.update(B_recomputed_max_abs_error=err.tolist(),
                  B_first_nonzero_ms=int(20*(k[enable]-start)) if enable is not None else None,
                  B_first_displacement_mm=float(1000*expected[enable,0]) if enable is not None else None,
                  B_max_abs_mm=float(1000*abs(expected[:,0]).max()),
                  B_min_direction_cosine=float((projection[nz]/expected[nz,0]).min()) if nz.any() else None)
    return result


def main():
    items = sorted((R/'receipts').glob('abc_[0-9][0-9]_*.json'))
    rows = [audit(x) for x in items]
    if '--complete' in sys.argv:
        assert len(rows)==84
    print(json.dumps(dict(audited=len(rows),complete=len(rows)==84,training_updates=0,
                          physics_steps=0,B_error_order=['disp_m','force_N','trend_N','lag_m'],
                          rows=rows),allow_nan=False))


if __name__=='__main__':
    main()
