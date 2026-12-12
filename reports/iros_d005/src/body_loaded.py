"""Read-only D005 body response audit, scored against frozen K or a named native ablation.

python -B "$F/src/body_loaded.py" entry05
python -B "$F/src/body_loaded.py" job_id/candidate --reference job_id/arm_only
All measurements here are post-run diagnostics. No action generation or physics.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation


F,R,V=(Path(os.environ[x]) for x in ('F','R','V'))
J=F/'jobs'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(d):
    r=read(d/'result.json')
    assert digest(d/'trace.npz')==r['trace']
    with np.load(d/'trace.npz',allow_pickle=False) as z:
        a={k:z[k] for k in ('qpos','qvel','low','sensor','drive','applied','wheel','signals') if k in z}
    return r,a


def native(d):
    h=d.parent
    assert h.parent==J
    receipt=read(F/'receipts'/(h.name+'.json'))
    assert digest(h/'result.json')==receipt['result_sha'] and digest(h/'issued.json')==receipt['issued_sha']
    job=read(h/'result.json')
    assert read(h/'native_plan.json')==job['meta']
    r,a=load(d)
    assert r==next(row for row in job['rows'] if row['id']==d.name)
    assert len(a['signals'])==r['physics_steps']
    if r['origin']:
        p,z=load(h/'prefix')
        assert p['steps']==r['origin']==len(z['signals'])==job['shared_steps']+job.get('reused_steps',0)
        assert job['shared']==p
        if job.get('reused_steps'):
            origin=J/job['prefix_from']
            assert (origin/'prefix').resolve()==(h/'prefix').resolve()
            assert digest(origin/'result.json')==read(F/'receipts'/(origin.name+'.json'))['result_sha']
        for k,x in a.items():
            prev=z[k]
            if k in ('qpos','qvel'):
                assert np.array_equal(prev[-1],x[0])
                prev=prev[:-1]
            a[k]=np.concatenate([prev,x])
    assert len(a['signals'])==len(a['drive'])==len(a['wheel'])==r['steps']
    assert len(a['low'])==len(a['sensor'])==r['decisions']==len(a['qpos'])-1
    return job['meta'],r,a


def comparison(meta,d,reference):
    if reference:
        m,r,x=native(reference)
        for k in ('root','task','friction','damping','arm','scale','params','phase'):
            assert m[k]==meta[k], k
        return str(reference.relative_to(J)),r,x
    key=meta['source']
    if type(key) is int:
        k=read(R/'src/panel.json')['K'][key]
        base=V/k['origin']/k['key']
    elif isinstance(key,str):
        base=R/'jobs'/key
    else:
        return None,None,None
    r,x=load(base)
    assert r['trace']==meta['K_trace'] and r['root']==meta['root']
    return 'K',r,x


def motion(q,v):
    A=Rotation.from_quat(np.roll(q[:,3:7],-1,axis=1)).as_matrix()
    return np.column_stack([np.sum(A[:,:,0]*v[:,:3],axis=1),np.sum(A[:,2,:]*v[:,3:6],axis=1),
                            q[:,2],np.arcsin(-A[:,2,0]),np.unwrap(np.arctan2(A[:,1,0],A[:,0,0]))])


def first(mask):
    x=np.flatnonzero(mask)
    return int(x[0]) if x.size else None


def peak(x):
    return float(np.max(abs(x))) if x.size else None


def check(d,reference=None):
    meta,r,x=native(d)
    compare,b,z=comparison(meta,d,reference)
    u=x['applied']
    low=x['low']
    n=len(u)
    # Hardware-independent canonical ABI: first 12 joints are leg targets
    # with a 0.35 rad scale, next four are wheel rates with a 6 rad/s scale.
    assert low.shape==(n,69)
    assert np.array_equal(x['sensor'][1:,52:75],low[:-1,46:69])
    assert np.array_equal(np.clip(low[:,30:46],-1.,1.).astype('f'),low[:,46:62])
    assert np.allclose((low[:,30:42]-low[:,14:26])*.35,low[:,2:14],atol=1.e-11,rtol=0.)
    assert np.array_equal(low[:,26:30],low[:,42:46])
    wheels=6.*low[:,58:62]
    assert np.allclose(x['drive'][:,12:16],np.repeat(wheels,10,axis=0)[:r['steps']],atol=3.e-7,rtol=1.e-7)
    g=x['signals']
    tr=x['wheel']
    assert np.array_equal(tr[:,12:16].all(axis=1),g[:,17].astype(bool))
    window=np.isin(g[:,0],[4,5])
    on=np.isin(g[::10,0],[4,5])
    assert r['loaded_n']==int(window.sum())
    y=motion(x['qpos'],x['qvel'])[:-1]
    ids=np.flatnonzero(on)
    signals=np.column_stack([u[:,:2],low[:,:2]])
    # Include any commanded pre-load or end-of-opening motion in the onset
    # timestamp. A final parking command is not a loaded intervention.
    active=signals!=0.
    k=first(on)
    loaded=signals[ids]
    out=dict(job=d.parent.name,id=d.name,mode=r['mode'],trace=r['trace'],source=meta['source'],
             task=r['task'],load=r['load'],events=r['events'],full=r['full'],early=r['early'],
             loaded_steps=int(window.sum()),matched_to=compare,
             first_loaded_tick=k,first_wheel_request=first(on & active[:,:2].any(axis=1)),
             first_leg_request=first(on & active[:,2:].any(axis=1)),
             unsupported_loaded=int(np.sum(window & (g[:,17]==0))))
    if not len(ids):
        return out
    slip=np.hypot(tr[window,4:8],tr[window,8:12])
    valid=np.isfinite(slip)
    out.update(request_peak=np.max(abs(loaded),axis=0).tolist(),
               drive_wheel_peak_rad_s=np.max(abs(wheels[ids]),axis=0).tolist(),
               sensed_wheel_peak_rad_s=np.max(abs(x['sensor'][ids,35:39]),axis=0).tolist(),
               leg_additive_peak_rad=peak(low[ids,2:14]),
               slip_peak_m_s=peak(slip[valid]),unobserved_slip_wheel_steps=int((~valid).sum()),
               station_max_mm=1000*peak(g[window,4]),heading_max_deg=peak(g[window,5]),
               arm_load_peak_N=peak(g[window,1]),real_speed_peak_m_s=peak(y[ids,0]),
               yaw_rate_peak_rad_s=peak(y[ids,1]),
               wheel_cmd_nonzero_steps=int(np.any(x['drive'][window,12:16]!=0.,axis=1).sum()))
    if z is None:
        return out
    size=min(n,len(z['applied']))
    common=np.flatnonzero(on[:size]&np.isin(z['signals'][::10,0][:size],[4,5]))
    out.update(common_loaded_ticks=len(common),reference_trace=b['trace'],reference_full=b['full'])
    if not len(common):
        return out
    delta=y[common]-motion(z['qpos'],z['qvel'])[common]
    offset=x['qpos'][common,:2]-z['qpos'][common,:2]
    diff=x['sensor'][common,:12]-z['sensor'][common,:12]
    angular=x['sensor'][common,35:39]-z['sensor'][common,35:39]
    obs=np.r_[np.zeros(4)]
    cmd=signals[common].copy()
    cmd[:,:2]-=z['applied'][common,:2]
    if 'low' in z:
        cmd[:,2:]-=z['low'][common,:2]
    difference=cmd!=obs
    projection={}
    for i,key in enumerate(('vx','yaw_rate','height','pitch')):
        tx=cmd[:,i]
        if np.any(difference[:,i]):
            projection[key]=dict(ticks=int(difference[:,i].sum()),
                                 gain=float((tx@delta[:,i])/(tx@tx)))
    out.update(body_delta_peak=np.max(abs(delta[:,:4]),axis=0).tolist(),
               base_xy_peak_mm=1000*peak(np.linalg.norm(offset,axis=1)),
               yaw_delta_peak_deg=float(np.rad2deg(peak(delta[:,4]))),
               actual_leg_delta_peak_rad=peak(diff), actual_wheel_delta_peak_rad_s=peak(angular),
               projected_response=projection)
    return out


def main(args):
    reference=J/args.reference if args.reference else None
    rows=[]
    for item in args.names:
        d=J/item
        if d.parent==J:
            rows.extend(check(d/r['id'],reference) for r in read(d/'result.json')['rows'])
        else:
            rows.append(check(d,reference))
    print(json.dumps(dict(read_only=True,physics_steps=0,training_updates=0,
        axes=['vx_m_s','yaw_rate_rad_s','height_m','pitch_rad'],rows=rows,
        definition='Absolute tick intersection of native open and hold. Projection is the unlagged least-squares slope through zero for simultaneous candidate minus comparator signals. A response also includes arm/contact changes. Causal attribution requires isolated paired ablations.'),
        allow_nan=False,sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+')
    parser.add_argument('--reference')
    main(parser.parse_args())
