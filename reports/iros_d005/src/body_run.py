"""D005 native no-contact response qualification. This is a station segment, never E12."""
import os
import sys
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

import runner as native
from scripts.multimodal.collect_feasibility import teacher_config
from learn import c, rt, read, put, seal, now
from body_control import Body, LIMIT

F = Path(os.environ['F'])
SRC = F/'src'
AXES = ('vx', 'yaw', 'height', 'pitch')
MODES = ('idle', *AXES, 'combined')
STEPS = 430
SIDE = ('pull','push')
NAMES = tuple(f'body_{s}_{m}' for s in SIDE for m in MODES)
PROTOCOL = dict(ticks=STEPS, tick_s=.02, dt_s=.002, command_limits=LIMIT.tolist(),
                settle=100, pulses=[[100,140,200,240],[240,280,340,380]],
                readout=[[165,200],[305,340]], gain_bounds=[.50,1.50],
                tracking='signed median plateau difference vs same-side idle, both polarities',
                clearance='fixed station, no door contact, full support after initial settle, original slip/tilt limits',
                source='station reset, home arm, clock only, original native plant, no E12 claim')


def command(mode):
    t=np.arange(STEPS)
    def smooth(x):
        a=np.clip(x,0.,1.)
        return a**3*(10.-15.*a+6.*a*a)
    pulse=sum(sign*smooth((t-a)/(b-a))*smooth((d-t)/(d-c))
              for (a,b,c,d),sign in zip(PROTOCOL['pulses'],(1,-1)))
    mask=np.asarray([mode in (axis,'combined') for axis in AXES])
    return pulse[:,None]*(LIMIT*mask)


def scene(side):
    # The original station remains fixed. Only the initial XY location is
    # offset from the parking point to the station, for no-load calibration.
    cfg=teacher_config(side,25,dict(id='tr_nominal',perturbation={}))
    yaw=cfg['base_yaw_rad']
    a=c.scene('iros-d005-no-contact',1 if side=='pull' else 3)
    a['perturbation']=dict(dx=float(cfg['travel_m']*np.cos(yaw)),dy=float(cfg['travel_m']*np.sin(yaw)),yaw=0.)
    assert a['side']==side and a['goal']==25
    return a


def collect(d, side, mode):
    source=scene(side)
    table=command(mode)
    w=native.n.World(rt.OLD9,source)
    try:
        native.configuration(w,'mid')
        native.n.clock_only(w)
        assert np.max(abs(w.d.qpos[:2]-w.j.station))<1.e-10
        b=Body(w)
        mp=w.writer.mapping
        qhome=w.m.key('home').qpos[mp.q]
        bounded=(qhome[16:]-mp.offset[16:])/mp.scale[16:]
        bounded[-1]=(2.*qhome[-1]-mp.offset[-1])/mp.scale[-1]
        assert np.all(abs(bounded)<=1.)
        plan=dict(side=side,mode=mode,protocol=PROTOCOL,scene=source,decision_sha=rt.sha(SRC/'decision.json'),
                  module=rt.sha(SRC/'body_control.py'),runner=rt.sha(__file__),
                  plant=rt.sha(rt.OLD9/f'B/native-models/{side}.mjb'),gains=b.gains.tolist(),
                  table_sha=hashlib.sha256(table.tobytes()).hexdigest())
        seal(d/'body_plan.json',plan)
        wave=[]; raw=[]; normal=[]; upper=[]; cost=Counter()
        before=w.j.observe
        def observe(data,q,v,*args,**kw):
            kw['return_wheel_slip']=True
            response=before(data,q,v,*args,**kw)
            z=w.j.last
            wave.append(np.r_[response.supported,response.normal,response.slip_long,response.slip_lat,
                             z['station_error_m'],z['heading_error_deg'],response.force_norm_sum,
                             q[mp.q[:12]],v[mp.dof[12:16]],data.ctrl[mp.actuator_ids[:16]],
                             data.actuator_force[mp.actuator_ids[:16]]])
            return response
        w.j.observe=observe
        o=w.observe()
        for k, u in enumerate(table):
            if o['done']:
                break
            if k%50==0:
                put(d/'progress.json',dict(at=now(),pid=os.getpid(),physics_steps=w.j.steps,
                                           training_updates=0,decisions=w.tick))
            b.set(*u[2:])
            upper.append(np.r_[u[:2],bounded])
            o=native.n.record_step(w,o,upper[-1],'student',cost)
            normal.append(b.nominal)
            raw.append(b.raw)
        assert cost['steps']==w.j.steps==len(wave) and cost['paid']==w.tick==len(raw)
        arr=w.writer.arrays
        applied=np.asarray(arr['action_clipped'])[:,:16]
        assert np.allclose(applied,np.clip(raw,-1.,1.),rtol=0.,atol=1.e-7)
        assert np.array_equal(np.asarray(upper).astype('f'),np.asarray(arr['high9_applied']).astype('f'))
        native.trace(d,requested=table[:w.tick],qpos=arr['qpos'],qvel=arr['qvel'],
                     high9=arr['high9_applied'],nominal=normal,raw=raw,low16=applied,
                     observed=np.asarray(wave),scale=mp.scale[:16],offset=mp.offset[:16],
                     leg_limits=w.m.jnt_range[[w.m.joint(x).id for x in mp.names[:12]]],
                     effort_limits=w.j.effort[mp.actuator_ids[:16]],gains=b.gains)
        return dict(physics_steps=w.j.steps,training_updates=0,decisions=w.tick,
                    events=w.j.i,event_log=w.j.events,failure=(w.j.failure or {}).get('reason'),
                    root=native.fingerprint(source),side=side,mode=mode,trace=rt.sha(d/'trace.npz'),
                    plan=rt.sha(d/'body_plan.json'),limits={k:w.cfg[k] for k in
                        ('position_tol_m','heading_tol_deg','park_slip_limit_m_s','tilt_limit_deg')})
    finally:
        w.close()


def body_signal(z):
    q,v=z['qpos'],z['qvel']
    rot=Rotation.from_quat(np.roll(q[:,3:7],-1,axis=1)).as_matrix()
    return np.column_stack([np.sum(v[:,:3]*rot[:,:,0],axis=1),
                            np.sum(v[:,3:6]*rot[:,2,:],axis=1),q[:,2],np.arcsin(-rot[:,2,0])])


def score(d, r):
    ref=d.parent/f"body_{r['side']}_idle"
    if d!=ref:
        idle=read(ref/'result.json')
        assert idle['trace']==rt.sha(ref/'trace.npz') and idle['root']==r['root']
    with np.load(d/'trace.npz',allow_pickle=False) as z,np.load(ref/'trace.npz',allow_pickle=False) as base:
        y=body_signal(z); y0=body_signal(base)
        g=z['observed']
        prefix=min(len(y),len(y0),101)
        common=bool(np.array_equal(z['qpos'][:prefix],base['qpos'][:prefix]) and
                    np.array_equal(z['qvel'][:prefix],base['qvel'][:prefix]) and
                    np.array_equal(z['low16'][:prefix-1],base['low16'][:prefix-1]))
        n=len(z['requested'])
        assert np.array_equal(z['requested'],command(r['mode'])[:n])
        assert np.allclose(z['raw'][:,:12]-z['nominal'][:,:12],
                           (z['requested'][:,2:]@z['gains'].T)/z['scale'][:12],atol=1.e-12)
        assert np.array_equal(z['raw'][:,12:],z['nominal'][:,12:])
        active=g[1000:]
        tracking={};checked=[]
        for i,axis in enumerate(AXES):
            if r['mode'] not in (axis,'combined'):
                continue
            gains=[]
            for sign,(lo,hi) in zip((1,-1),PROTOCOL['readout']):
                if min(len(y),len(y0))>=hi:
                    gains.append(float(np.median(y[lo:hi,i]-y0[lo:hi,i])/(sign*LIMIT[i])))
            passed=bool(len(gains)==2 and min(gains)>=.5 and max(gains)<=1.5)
            tracking[axis]=dict(gains=gains,passed=passed)
            checked.append(passed)
        lim=r['limits']
        slip=np.hypot(active[:,8:12],active[:,12:16])
        contact_valid=bool(len(active) and np.isfinite(slip).all())
        peak_slip=float(slip.max()) if contact_valid else None
        margin=float(np.min(np.minimum(g[:,19:31]-z['leg_limits'][:,0],z['leg_limits'][:,1]-g[:,19:31])))
        excursion=float(g[:,16].max());heading=float(g[:,17].max())
        support_lost=int(np.sum(~active[:,:4].astype(bool).all(axis=1)))
        wheel_target=z['low16'][:,12:]*z['scale'][12:]
        wheel_rms=np.sqrt(np.mean((g[::10,31:35]-wheel_target)**2,axis=0))
        saturated=int((abs(active[:,51:67])>=z['effort_limits']).any(axis=1).sum())
        feasible=bool(n==STEPS and len(g)==10*STEPS and not r['failure'] and common and
                      contact_valid and peak_slip<=lim['park_slip_limit_m_s'] and not support_lost and
                      excursion<=lim['position_tol_m'] and heading<=lim['heading_tol_deg'] and
                      margin>0. and g[:,18].max()<1.e-7 and not saturated and abs(z['raw']).max()<=1.)
        return dict(prefix_equal=common,tracked=tracking,no_load_valid=feasible,
                    qualified=bool(feasible and all(checked)),station_max_m=excursion,heading_max_deg=heading,
                    lost_after_settle=support_lost,slip_peak_m_s=peak_slip,min_margin_rad=margin,
                    wheel_rmse_rad_s=wheel_rms.tolist(),saturated_steps=saturated,
                    wheel_measured_peak_rad_s=abs(g[:,31:35]).max(axis=0).tolist(),
                    max_contact_N=float(g[:,18].max()))


def gate(folder):
    rechecked={}
    for name in NAMES:
        d=folder.parent/name
        row=read(d/'result.json')
        assert row['trace']==rt.sha(d/'trace.npz') and row['plan']==rt.sha(d/'body_plan.json')
        assert read(d/'body_plan.json')['module']==rt.sha(SRC/'body_control.py')
        s=score(d,row)
        assert all(row[k]==v for k,v in s.items())
        rechecked[name]=s
    good={m:all(rechecked[f'body_{side}_{m}']['qualified'] for side in SIDE) for m in MODES}
    return dict(physics_steps=0,training_updates=0,qualified=all(good.values()),
                modes=good,checks=rechecked,protocol=PROTOCOL,body_sha=rt.sha(SRC/'body_control.py'))


def main(name,d):
    assert __debug__ and d.is_absolute() and not (d/'result.json').exists()
    dec=read(SRC/'decision.json')
    assert dec['decision_id']=='IROS-D005' and dec['allow_new_dispatch'] and dec['allow_new_physical_jobs']
    assert dec['allowed_simulation_only'] and not dec['real_hardware'] and not dec['formal_tests']
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and dec['source_commit']==native.rev
    if name=='body_gate':
        result=gate(d)
    else:
        assert name in NAMES
        _,side,mode=name.split('_')
        result=collect(d,side,mode)
        result.update(score(d,result))
    result.update(key=name,pid=os.getpid(),at=now(),decision_sha=rt.sha(SRC/'decision.json'))
    put(d/'result.json',result)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
