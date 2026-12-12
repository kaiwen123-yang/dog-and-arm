"""Read-only D006 body response audit. Example:
python -B "$G/src/posture_audit.py" first03:speed first06:speed
python -B "$G/src/posture_audit.py" first03:speed --reference first03:arm
"""
import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from n6_check import load

G=Path(os.environ['G'])


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@lru_cache(None)
def calibration(side):
    name='posture_'+side+'_hpr'
    d=G/'jobs'/name
    s=read(G/'receipts'/(name+'.json'))
    assert sha(d/'result.json')==s['result_sha']
    row=read(d/'result.json')
    assert row['qualified'] and sha(d/'trace.npz')==row['trace']
    assert sha(d/'body_plan.json')==row['plan']
    with np.load(d/'trace.npz',allow_pickle=False) as z:
        B=z['gains']
        assert np.array_equal(B,np.asarray(read(d/'body_plan.json')['gains']))
    return B


def first(a):
    ix=np.flatnonzero(a)
    return int(ix[0]) if len(ix) else None


def peak(a):
    return np.max(abs(a),axis=0).tolist() if len(a) else None


def state(x):
    q,v=x['qpos'][:-1],x['qvel'][:-1]
    R=Rotation.from_quat(np.roll(q[:,3:7],-1,axis=1)).as_matrix()
    return np.column_stack((np.sum(R[:,:,0]*v[:,:3],axis=1),np.sum(R[:,2,:]*v[:,3:6],axis=1),
                            q[:,2],np.arcsin(-R[:,2,0]),np.arctan2(R[:,2,1],R[:,2,2])))


def request(x):
    return np.column_stack((x['applied'][:,:2],x['low'][:,:2],x['roll']))


def active(x):
    return np.isin(x['signals'][:,0],[4,5])


def validate(m,r,x):
    low=x['low']
    cmd=request(x)
    q=x['qpos']
    v=x['qvel']
    sensor=x['sensor']
    leg=np.array([j for i in range(4) for j in range(7+4*i,10+4*i)])
    wheels=np.arange(9,22,4)
    assert np.allclose(sensor[:,:12],q[:-1,leg],atol=3.e-7,rtol=0.)
    assert np.allclose(sensor[:,35:39],v[:-1,wheels],atol=3.e-7,rtol=1.e-6)
    assert np.allclose(low[:,2:14],cmd[:,2:]@calibration(m['scene']['side']).T,atol=1.e-11,rtol=0.)
    assert np.allclose(.35*(low[:,30:42]-low[:,14:26]),low[:,2:14],atol=1.e-11,rtol=0.)
    assert np.array_equal(low[:,42:46],low[:,26:30])
    assert np.allclose(x['drive'][:,12:16],np.repeat(low[:,58:62]*6.,10,axis=0)[:r['steps']],
                       atol=3.e-7,rtol=1.e-6)


def single(label,m,r,x):
    validate(m,r,x)
    sig=x['signals']
    w=x['wheel']
    mask=active(x)
    k=np.flatnonzero(mask[::10])
    z=sig[mask]
    out=dict(label=label,root=r['root'],task=r['task'],load=r['load'],events=r['events'],
             full=r['full'],early=r['early'],from_zero=r['from_zero'],failure=r['failure'],
             trace=r['trace'],loaded_steps=len(z),tracking_ticks=len(k),ik_rejects=r['ikfail'])
    if not len(k):
        return out
    y=state(x)
    u=request(x)
    slip=np.hypot(w[mask,4:8],w[mask,8:12])
    ok=np.isfinite(slip)
    changes=np.diff(u[k,2:],axis=0)
    legdelta=x['low'][k,2:14]
    out.update(loaded_steps_unsupported=int((z[:,17]==0).sum()),unmeasured_slip_points=int((~ok).sum()),
               slip_peak_m_s=peak(slip[ok]),station_max_mm=float(z[:,4].max()*1000),
               force_peak_N=float(z[:,1].max()),tcp_peak_mm=float(z[:,2].max()*1000),
               last_tcp_components_mm=(z[-1,8:11]*1000).tolist(),
               command_peak=peak(u[k]),request_step_peak=peak(changes),
               leg_command_step_peak_rad=peak(np.diff(legdelta,axis=0).ravel()),
               wheel_actual_peak_rad_s=peak(x['sensor'][k,35:39]),
               body_peak_vs_first_loaded=peak(y[k]-y[k[0]]),
               initial_response_tick=first(mask[::10] & np.any(u[:,2:]!=0.,axis=1)))
    return out


def compare(left,right):
    (m,r,x),(b,t,w)=left,right
    validate(b,t,w)
    for k in ('scene','task','load','friction','damping','params','arm','scale','root'):
        assert m[k]==b[k],k
    n=min(len(x['applied']),len(w['applied']))
    steps=min(len(x['drive']),len(w['drive']))
    ix=np.flatnonzero(active(x)[:steps:10]&active(w)[:steps:10])
    diff=x['drive'][:steps]-w['drive'][:steps]
    switch=first(np.any(diff!=0.,axis=1))
    out=dict(common_loaded_ticks=len(ix),first_drive_diff_step=switch,reference_trace=t['trace'],
             reference_full=t['full'],reference_early=t['early'])
    if not len(ix):
        return out
    u=request(x)[:n]-request(w)[:n]
    y=state(x)[:n]-state(w)[:n]
    ix=ix[ix<n]
    P=x['sensor'][ix]-w['sensor'][ix]
    q=x['qpos'][ix,:2]-w['qpos'][ix,:2]
    error=(x['signals'][10*ix,8:11]-w['signals'][10*ix,8:11])*1000.
    projection={}
    for i,axis in enumerate(('vx','wz','height','pitch','roll')):
        a=u[ix,i]
        count=int((abs(a)>1.e-6).sum())
        # Reject slopes based only on numerical noise or a few onset samples.
        if count>=10 and np.max(abs(a))>=1.e-4:
            projection[axis]=dict(ticks=count,gain=float((a@y[ix,i])/(a@a)))
    out.update(projection=projection,command_delta_peak=peak(u[ix]),body_delta_peak=peak(y[ix]),
               leg_encoder_delta_peak_rad=peak(P[:,:12].ravel()),wheel_delta_peak_rad_s=peak(P[:,35:39].ravel()),
               max_xy_delta_mm=float(1000*np.linalg.norm(q,axis=1).max()),
               tcp_component_delta_peak_mm=peak(error),last_common_tcp_delta_mm=error[-1].tolist())
    return out


def main(args):
    base=load(args.reference) if args.reference else None
    rows=[]
    for label in args.labels:
        candidate=load(label)
        op=single(label,*candidate)
        if base is not None:
            op.update(paired=compare(candidate,base))
        rows.append(op)
    return dict(read_only=True,physics_steps=0,training_updates=0,reference=args.reference,rows=rows,
                body_axes=['vx_m_s','yaw_rate_rad_s','height_m','pitch_rad','roll_rad'],
                tcp_axes=['tangential','radial','vertical'],
                note='The projected response uses the unlagged origin-constrained slope between command and measured differences, at the same absolute ticks during joint opening or hold. Different arm and contact states can affect the slope. Examine matched ablations before attribution.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('labels',nargs='+')
    parser.add_argument('--reference')
    print(json.dumps(main(parser.parse_args()),allow_nan=False,sort_keys=True))
