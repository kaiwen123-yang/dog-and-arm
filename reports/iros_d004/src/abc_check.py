"""Independent post-integration check of frozen ABC evidence. No actor calls."""
import numpy as np
from compare import sha, read, raw, same
from learning.multimodal.judge import PHASES
from native2 import fingerprint


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def peak(x):
    return float(np.max(x)) if len(x) else None


def targets(a, r, offset, scale):
    # Native high9 is stored as float32, control contains the actual request
    # before high9 logging. Reconstruct the unbiased post-interpolation servo.
    u = a['control'][:, -7:-1]
    q = offset + scale * u.clip(-1, 1)
    steps = np.arange(len(a['signals']))
    tick, sub = divmod(steps, 10)
    y = q[tick].copy()
    if r['sw'] is not None:
        idx = (tick >= r['sw']) & (tick > 0) & (sub < 9)
        prev = q[tick[idx]-1]
        y[idx] = prev + (y[idx] - prev) * ((sub[idx,None]+1) / 10.)
    return y


def verdict(a, r):
    u, c, f, obs = [a[k] for k in ('applied','control','signals','sensor')]
    assert all(np.isfinite(v).all() for k,v in a.items() if k != 'image_sha')
    assert len(u) == len(c) == len(obs) == r['hidden_invariance'] == r['decisions']
    assert len(u)+1 == len(a['qpos']) == len(a['qvel'])
    assert (len(u)-1)*10 < len(f) == r['steps'] <= len(u)*10
    assert same(c[:,0], np.arange(len(u))) and same(c[:,1], f[::10,0])
    assert same(u,c[:,-9:].astype('f')) and same(obs[1:,68:75],u[:-1,2:])
    assert same(obs[:,-2],(np.arange(len(c))*.02).astype(obs.dtype))
    assert same(a['exposure'][:,0],5*np.arange(r['frames']))
    assert len(a['image_sha']) == r['frames'] and not r['oracle']
    assert np.allclose(np.linalg.norm(f[:,8:11],axis=1),f[:,2],rtol=1e-6,atol=1e-8)
    assert np.allclose(np.linalg.norm(f[:,14:17],axis=1),f[:,1],rtol=1e-6,atol=1e-8)
    assert abs(f[:,1].max()-r['peak']) < 1e-7
    pos = 0
    for i, ev in enumerate(r['event_log']):
        end = ev['end_step']
        assert ev['phase'] == PHASES[i] and abs(ev['time_s']-.002*end)<1e-6
        assert end>pos and (f[pos:end,0] == i).all()
        pos = end
    assert len(r['event_log']) == r['events'] <= 12 and (f[pos:,0] == r['events']).all()
    full = r['events'] == 12 and r['failure'] is None
    assert full == r['full'] and (not full or pos == len(f))
    enter = first(c[:,7] > .5)
    early = bool(enter is not None and f[10*enter,0]<2)
    assert enter == (r['entry'] or {}).get('tick') and early == (r['entry'] or {}).get('early',False)
    load_mask = (f[:,0] == 4) | (f[:,0] == 5)
    loaded = f[load_mask]
    bad = load_mask & ((f[:,1]>6) | (f[:,2]>.005) | (f[:,4]>.020) | (f[:,5]>2))
    assert not bad[:-1].any() and not (bad[-1] and full)
    flags = []
    if not full:
        end = r['first_failure']
        assert end['step'] == len(f) and end['reason'] == r['failure']
        assert abs(end['net_door_n']-f[-1,1])<1e-7 and abs(end['tcp_handle_m']-f[-1,2])<1e-7
        if r['failure'] == 'grip_base_handle_or_load_limit':
            if f[-1,1]>6: flags.append('net_force')
            if f[-1,2]>.005: flags.append('TCP')
            if f[-1,4]>.020 or f[-1,5]>2: flags.append('zone')
            assert flags
        else:
            flags.append(r['failure'])
    return dict(full=full, violations=flags, early=early, permit=enter,
                steps=len(f), E=r['events'], loaded_steps=len(loaded),
                loaded_peak_N=peak(loaded[:,1]), loaded_tcp_mm=peak(loaded[:,2]*1000),
                peak_abs_hinge_deg_s=peak(np.rad2deg(abs(loaded[:,13]))),
                unsupported=int((loaded[:,17]==0).sum()), not_both=int((loaded[:,6]==0).sum()),
                terminal_xyz_trz_mm=(1000*loaded[-1,8:11]).tolist() if len(loaded) else None)


def verify(d, parent):
    plan = read(d / 'abc_plan.json')
    r = read(d / 'native.json')
    assert r['trace'] == sha(d / 'trace.npz') and r['plan'] == sha(d / 'abc_plan.json')
    assert r['key'] == d.name and r['job'] == plan['jobs'][d.name]
    j = r['job']
    scene = plan['scenes'][j['scene']]
    assert fingerprint(scene) == r['root'] and scene['side']+str(scene['goal']) == r['task']
    a = raw(d)
    v = verdict(a,r)
    vv = targets(a,r,a['offset'],a['scale'])
    residual = abs(a['drive_2ms'][:,6:]-vv).max()
    assert residual < 1e-10, residual
    v.update(root=r['root'], task=r['task'], arm=j['controller'], load=j['load'],
             drive_residual_rad=float(residual), trace=r['trace'])
    if parent is None:
        assert j['controller']=='K' and plan['comparator'] is None
        return dict(v, verified=True)
    old = read(parent / 'result.json')
    assert old['trace'] == sha(parent / 'trace.npz') == plan['comparator']
    assert old['job']['controller']=='K' and old['task']==r['task'] and old['root']==r['root']
    assert all(j[k]==old['job'][k] for k in ('scene','pull','push','load'))
    assert old['entry']==r['entry'] and old['sw']==r['sw']
    b = raw(parent)
    ref = verdict(b,old)
    assert same(a['image_sha'],b['image_sha']) and same(a['exposure'],b['exposure'])
    n = min(len(a['applied']),len(b['applied']))
    delta = a['applied'][:n]-b['applied'][:n]
    diff = first((delta!=0).any(1))
    arm_diff = first((delta[:,2:8]!=0).any(1))
    t = n if diff is None else diff
    assert diff == arm_diff
    for key, stop in [('qpos',t+1),('qvel',t+1),('applied',t),('signals',10*t),('sensor',t+1)]:
        assert same(a[key][:stop], b[key][:stop]), (d.name,key,t)
    if diff is None:
        assert len(a['signals'])==len(b['signals']) and v['full']==ref['full']
    kdrive = targets(b,old,a['offset'],a['scale'])
    m = min(len(kdrive),len(vv))
    dz = np.abs(a['drive_2ms'][:m,6:]-kdrive[:m]).max(axis=1)
    sub = first(dz>1e-12)
    assert (sub is None and diff is None) or (sub is not None and diff is not None and sub//10==diff), (sub,diff)
    c = a['control']
    start = first(c[:,3]==4)
    if diff is not None:
        assert start is not None and diff>=start
    aux = a['aux']
    f = a['signals']
    offset = c[:,2]-r['detail']['begin4']
    assert same(aux[:,0],offset)
    active = (offset>=0) & (c[:,2]<r['detail']['release'])
    assert np.max(abs(aux[:,2]))<=.0026+1e-12
    assert not np.any(aux[offset<50,2])
    phases = {}
    for key,mask in [('startup',(offset>=0)&(offset<58)),('catchup',(offset>=58)&(offset<=105)),
                     ('terminal',(c[:,2]>r['detail']['decel']) & active)]:
        u = f[np.repeat(mask,10)[:len(f)]]
        phases[key] = dict(steps=len(u),peak_N=peak(u[:,1]),speed_deg_s=peak(np.rad2deg(abs(u[:,13]))),
                           tcp_mm=peak(1000*u[:,2]))
    return dict(v,K_trace=old['trace'],K_full=ref['full'],K_violations=ref['violations'],K_early=ref['early'],
                K_events=old['events'],verified=True,prefix_equal=True,fixed_configuration=True,
                changed_applied=diff is not None,prefix_decisions=t,first_diff=diff,template_start=start,
                first_diff_ms=None if diff is None else 20*(diff-start),
                first_servo_substep_zero_based=sub,first_servo_delta_rad=None if sub is None else float(dz[sub]),
                peak_servo_delta_rad=peak(dz),peak_arm_request_delta=peak(abs(delta[:,2:8])),
                first_B_disp=first(aux[:,2]!=0),peak_B_disp_mm=peak(1000*abs(aux[:,2])),
                max_index_advance=peak(aux[:,1]),phases=phases)
