"""D006 native station probes. Reuse only the already-paid same-side idle baseline."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import body_run as prior
from learn import rt, now, read, put, seal
from posture_control import Body, Allocator, LIMITS, SLEW


SRC=Path(__file__).resolve().parent
F=Path(os.environ['F'])
MODES=dict(height=(0.,0.,1,0,0),pitch=(0.,0.,0,1,0),roll=(0.,0.,0,0,1),
           hp=(0.,0.,-1,1,0),hpr=(0.,0.,-1,1,1),
           whole=(.008,-.004,-1,1,1),mirror=(.008,-.004,-1,1,-1))
NAMES=[f'posture_{s}_{m}' for s in ('pull','push') for m in MODES]
AXES=('vx','yaw','height','pitch','roll')
PROTOCOL=dict(station='original',contact=False,ticks=430,tick_s=.02,physics_s=.002,
              pulse_ticks=[[100,140,180,220],[220,260,300,340]],
              readout=[[150,180],[270,300]],axes=AXES,limits=LIMITS.tolist(),slew=SLEW.tolist(),
              gain_bounds=[.5,1.5],smooth='5-tap [1,2,3,2,1]/9 on slew-limited posture',
              definition='Original D005 same-side idle paired, signed median achieved change during each plateau. No E12 outcome.')


def target(mode):
    x=np.asarray(MODES[mode],float)
    x[2:]*=LIMITS
    return x


def waveform(mode):
    idx=np.arange(PROTOCOL['ticks'])
    def ease(a):
        t=np.clip(a,0.,1.)
        return t**3*(10.-15.*t+6.*t*t)
    pulse=sum(sign*ease((idx-a)/(b-a))*ease((d-idx)/(d-c))
              for (a,b,c,d),sign in zip(PROTOCOL['pulse_ticks'],(1,-1)))
    arr=pulse[:,None]*target(mode)
    alloc=Allocator()
    for row in arr:
        row[2:]=alloc.step(row[2:])
    assert not alloc.clips and (arr[-1]==0.).all()
    return arr


def parent(side):
    name=f'body_{side}_idle'
    d=F/'jobs'/name
    assert rt.sha(d/'result.json')==read(F/'receipts'/(name+'.json'))['result_sha']
    r=read(d/'result.json')
    assert rt.sha(d/'trace.npz')==r['trace'] and r['qualified']
    return d,r


def body_signal(a):
    q=a['qpos']
    mat=Rotation.from_quat(np.roll(q[:,3:7],-1,axis=1)).as_matrix()
    return np.column_stack([prior.body_signal(a),np.arctan2(mat[:,2,1],mat[:,2,2])])


def score(d,r):
    ref,base=parent(r['side'])
    assert r['root']==base['root'] and r['idle']==base['trace']
    assert r['trace']==rt.sha(d/'trace.npz') and r['plan']==rt.sha(d/'body_plan.json')
    with np.load(d/'trace.npz',allow_pickle=False) as z,np.load(ref/'trace.npz',allow_pickle=False) as b:
        y=body_signal(z); original=body_signal(b)
        g=z['observed']
        n=len(z['requested'])
        assert len(g)==r['physics_steps'] and n==r['decisions']
        common=bool(np.array_equal(z['qpos'][:101],b['qpos'][:101]) and
                    np.array_equal(z['qvel'][:101],b['qvel'][:101]) and
                    np.array_equal(z['low16'][:100],b['low16'][:100]))
        u=z['requested']
        assert np.array_equal(u,waveform(r['mode'])[:n])
        assert np.allclose(z['raw'][:,:12]-z['nominal'][:,:12],
                           (u[:,2:]@z['gains'].T)/z['scale'][:12],atol=1.e-12,rtol=0.)
        assert np.array_equal(z['raw'][:,12:],z['nominal'][:,12:])
        intended=target(r['mode'])
        tracked={}
        for i,axis in enumerate(AXES):
            if intended[i]==0:
                continue
            gains=[]
            for sign,(lo,hi) in zip((1,-1),PROTOCOL['readout']):
                if n>=hi:
                    gains.append(float(np.median(y[lo:hi,i]-original[lo:hi,i])/(sign*intended[i])))
            tracked[axis]=dict(gains=gains,passed=bool(len(gains)==2 and min(gains)>=.5 and max(gains)<=1.5))
        g1=g[1000:]
        slip=np.hypot(g1[:,8:12],g1[:,12:16])
        peak=float(slip.max()) if len(slip) and np.isfinite(slip).all() else None
        unsupported=int(np.sum(~g1[:,:4].astype(bool).all(axis=1)))
        sat=int(np.sum(np.any(abs(g1[:,51:67])>=z['effort_limits'],axis=1)))
        lo,hi=z['leg_limits'].T
        margin=float(np.min(np.minimum(g[:,19:31]-lo,hi-g[:,19:31])))
        limits=r['limits']
        station=float(g[:,16].max())
        heading=float(g[:,17].max())
        tilt=float(np.rad2deg(abs(y[:,3:]).max()))
        contact=float(g[:,18].max())
        valid=bool(n==430 and len(g)==4300 and common and not r['failure'] and
                   peak is not None and peak<=limits['park_slip_limit_m_s'] and
                   station<=limits['position_tol_m'] and heading<=limits['heading_tol_deg'] and
                   not unsupported and not sat and margin>0. and tilt<limits['tilt_limit_deg'] and
                   contact<1.e-7 and abs(z['raw']).max()<=1.)
        return dict(prefix_equal=common,no_load_valid=valid,tracked=tracked,
                    qualified=bool(valid and all(x['passed'] for x in tracked.values())),
                    posture_pass=bool(valid and all(tracked[k]['passed'] for k in AXES[2:] if k in tracked)),
                    station_max_m=station,heading_max_deg=heading,tilt_max_deg=tilt,
                    lost_after_settle=unsupported,slip_peak_m_s=peak,min_margin_rad=margin,
                    saturated_steps=sat,max_contact_N=contact,
                    leg_step_peak_rad=float(np.max(abs(np.diff(u[:,2:]@z['gains'].T,axis=0)))) if n>1 else None,
                    joint_change_max_rad=float(abs(g[:,19:31]-b['observed'][:len(g),19:31]).max()),
                    measured_peak=np.max(abs(y-original[:len(y)]),axis=0).tolist())


def gate(d):
    checked={}
    for name in NAMES:
        home=d.parent/name
        result=read(home/'result.json')
        assert result['module']==rt.sha(SRC/'posture_control.py') and result['runner']==rt.sha(__file__)
        computed=score(home,result)
        assert all(result[k]==v for k,v in computed.items())
        checked[name]=computed
    ok={m:all(checked[f'posture_{s}_{m}']['qualified'] for s in ('pull','push')) for m in MODES}
    return dict(physics_steps=0,training_updates=0,checks=checked,modes=ok,protocol=PROTOCOL,
                qualified=all(ok.values()),hp_qualified=all(ok[k] for k in ('height','pitch','hp')),
                hpr_qualified=all(ok[k] for k in ('height','pitch','roll','hp','hpr')),
                whole_qualified=all(ok[k] for k in ('height','pitch','roll','hp','hpr','whole')),
                mirror_qualified=all(ok[k] for k in ('height','pitch','roll','hp','hpr','mirror')))


def main(key,d):
    assert __debug__ and d.name==key and not (d/'result.json').exists()
    dec=read(SRC/'decision.json')
    assert dec['decision_id']=='IROS-D006' and dec['allow_new_dispatch'] and dec['allow_new_physical_jobs']
    assert dec['allowed_simulation_only'] and not dec['real_hardware'] and not dec['formal_tests']
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and prior.native.rev==dec['source_commit']
    assert rt.sha(F/'src/decision.json')==dec['previous_sha256']
    if key=='posture_gate':
        r=gate(d)
    else:
        assert key in NAMES
        _,s,m=key.split('_')
        _,idle=parent(s)
        # The historical collector writes only under d. Its compatibility
        # plan identifies its own D005 source. Seal the D006 wrapper separately.
        spec=dict(decision_sha=rt.sha(SRC/'decision.json'),idle=idle['trace'],protocol=PROTOCOL,
                  target=target(m).tolist(),runner=rt.sha(__file__),module=rt.sha(SRC/'posture_control.py'),
                  collector=rt.sha(prior.__file__),mode=m,side=s)
        seal(d/'posture_plan.json',spec)
        with patch.object(prior,'Body',Body),patch.object(prior,'PROTOCOL',PROTOCOL),patch.object(prior,'command',waveform):
            r=prior.collect(d,s,m)
        r.update(idle=idle['trace'],posture_plan=rt.sha(d/'posture_plan.json'))
        r.update(score(d,r))
    put(d/'result.json',dict(r,key=key,at=now(),pid=os.getpid(),decision_sha=rt.sha(SRC/'decision.json'),
                             module=rt.sha(SRC/'posture_control.py'),runner=rt.sha(__file__)))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
