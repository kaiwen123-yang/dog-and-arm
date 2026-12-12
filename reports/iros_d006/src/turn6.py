"""Nominal post-grasp world-Z wrist yaw on top of the installed D005 seed.

All indices are *nominal* clock samples. The existing policy can read them at
a different decision time. No live pose, force, contact, load or judge input.
"""
import hashlib
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from yaw_seed import _solve, direction, ease


def digest(m,stop):
    h=hashlib.sha256()
    for table in (m.original,m.nav.ref,m.nominal,m.ref):
        h.update(table[:stop].tobytes())
    return h.hexdigest()


def geometry(m,indices,path,profile):
    # Reconstruct the pose after quantizing to the native normalized target,
    # and compare the effective centre including Regular's rotated pad offset.
    ik=m.ik
    d=mj.MjData(ik.m)
    peak_p=peak_r=0.
    realized=[]
    for j,k in enumerate(indices):
        d.qpos[:]=m.nominal[k]
        d.qpos[ik.q]=m.off+m.scale*m.original[k,2:8]
        mj.mj_kinematics(ik.m,d)
        R=d.site_xmat[ik.site].reshape(3,3).copy()
        p=d.site_xpos[ik.site].copy()
        d.qpos[ik.q]=path[j]
        mj.mj_kinematics(ik.m,d)
        Q=d.site_xmat[ik.site].reshape(3,3)
        u=max(0.,min(1.,(k-m.begin)/50.,(m.end+55-k)/55.))
        pad=m.mag*u*u*(3.-2.*u)*(1. if m.side=='pull' else -1.)
        diff=d.site_xpos[ik.site]-p+pad*(direction(Q)-direction(R))
        rot=Rotation.from_matrix(Q@R.T)
        residual=Rotation.from_euler('z',-profile[j],degrees=True)*rot
        peak_p=max(peak_p,float(np.linalg.norm(diff)))
        peak_r=max(peak_r,float(residual.magnitude()))
        realized.append(float(np.rad2deg(rot.as_rotvec()[2])))
    return peak_p,peak_r,realized


def solve(m,angle_deg,first=120,last=250):
    assert int(first)==first and int(last)==last
    first,last=int(first),int(last)
    angle=float(angle_deg)
    assert np.isfinite(angle) and 0<=first<last<m.begin6-m.begin4
    assert getattr(m,'yaw_seed_installed',False), 'apply the D005 nominal yaw first'
    base=m.begin4
    lo=base+first
    hi=base+last
    width=hi-lo
    rise=np.array([ease(i/width) for i in range(width+1)])
    args=getattr(m,'args',{})
    bound=1.+max(0.,args.get('rate',0.))+max(0.,args.get('surge',0.),args.get('boost',0.))
    best=None
    for iteration in range(3):
        # D005's solver starts at begin4 - 121. Its input pose and command
        # here are already the fully solved +5 degree reference, not K.
        fractions=np.r_[np.zeros(first+121),rise]
        frames,all_q,metrics=_solve(m,angle,fractions)
        start=first+121
        indices=frames[start:]
        assert indices[0]==lo and indices[-1]==metrics['finish_index']
        path=all_q[start:].copy()
        q0=m.off+m.scale*m.original[indices,2:8]
        path[[0,-1]]=q0[[0,-1]]
        increments=abs(np.diff(path,axis=0))
        nominal=float(increments.max())
        # The release and retreat template run at the unaccelerated rate.
        before_release=float(increments[:m.begin6-lo].max())
        worst=max(nominal,before_release*bound)
        if best is None or worst<best[0]:
            best=(worst,indices,path,rise.copy(),metrics,iteration+1)
        if worst<=.027: break
        # Smooth the fastest wrist segment by reparameterizing yaw against
        # the cumulative joint path, always resolving TCP at its own time.
        arc=np.r_[0.,np.cumsum(increments[:width].max(axis=1))]
        if arc[-1]<1.e-10:break
        grid=np.arange(width)+.5
        speed=np.array([ease(min(t,width-t)/max(1.,.14*width)) for t in grid])
        progress=np.r_[0.,np.cumsum(speed)]
        rise=np.interp(arc[-1]*progress/progress[-1],arc,rise)
        rise[0],rise[-1]=0.,1.
    worst,indices,path,rise,metrics,iteration=best
    retreat=metrics['withdraw_index']
    finish=metrics['finish_index']
    weights=np.array([rise[min(i,width)]*ease((finish-k)/(finish-retreat)) for i,k in enumerate(indices)])
    profile=angle*weights
    assert profile[0]==0. and profile[-1]==0. and np.all(profile[width:retreat-lo+1]==angle)
    # Check the exact values that will be installed at both references.
    normalized=((path-m.off)/m.scale).astype(m.original.dtype)
    path=m.off+m.scale*normalized
    pe,ae,actual=geometry(m,indices,path,profile)
    margin=np.minimum(path-m.ik.bounds[:,0],m.ik.bounds[:,1]-path)
    step=abs(np.diff(path,axis=0))
    changed=np.flatnonzero((normalized[1:-1]!=m.original[indices[1:-1],2:8]).any(1))
    report=dict(angle_deg=angle,first=first,last=last,first_index=int(lo),last_index=int(hi),
                withdraw_index=retreat,finish_index=finish,clock='nominal',
                first_modified_offset=first+1+int(changed[0]) if len(changed) else None,
                achieved_at_last_deg=actual[width],achieved_at_release_deg=actual[m.begin6-lo],
                peak_position_error_mm=1000*pe,peak_orientation_error_rad=ae,
                peak_joint_step_rad=float(step.max()),joint_margin_rad=float(margin.min()),
                joint_margin_each_rad=margin.min(axis=0).tolist(),step_over_028=int((step>.028).any(1).sum()),
                path_iterations=iteration,nominal_rate_upper=bound,
                rate_scaled_step_bound_rad=worst,rate_scaled_bound_under_limit=bool(worst<=.028),
                peak_yaw_step_deg=float(abs(np.diff(profile)).max()))
    report['ok']=bool(len(changed)>0 and np.isfinite(path).all() and margin.min()>=0.
                      and step.max()<=.028 and pe<2.e-5 and ae<2.e-4)
    return indices[1:-1],normalized[1:-1],path[1:-1],report


def apply(m,angle_deg,first=120,last=250):
    """Install once per actor after +5° re-seeding and before retiming."""
    if float(angle_deg)==0.:
        return dict(ok=True,installed=False,angle_deg=0.,first=first,last=last)
    assert not getattr(m,'turn6_installed',False)
    indices,commands,path,report=solve(m,angle_deg,first,last)
    report['installed']=False
    if not report['ok']:return report
    assert int(m.nav.obs.cursor)<=int(indices[0])
    assert np.max(abs(commands))<=1.+1.e-8
    old=digest(m,indices[0])
    for ref in (m.original,m.nav.ref):
        ref[indices,2:8]=commands
    for poses in (m.nominal,m.ref):
        poses[np.ix_(indices,m.ik.q)]=path
    assert digest(m,indices[0])==old
    m.turn6_installed=True
    return dict(report,installed=True,prefix_sha256=old,prefix_identical=True)
