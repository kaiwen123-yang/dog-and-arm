"""D005 horizontal wrist reorientation on the immutable K template.

No live state, observation, controller output or physics integration. A separate
kinematic workspace solves the nominal pose, including the rotation of K's pad
translation. Install only a complete, bounded path, including its return to K.
"""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


def ease(z):
    x=min(1.,max(0.,float(z)))
    return x*x*x*(10.-15.*x+6.*x*x)


def direction(R):
    v=np.array([R[1,1],-R[0,1],0.])
    return v/max(1.e-8,np.linalg.norm(v))


def _solve(m,angle,rise):
    ik=m.ik
    model=ik.m
    d=mj.MjData(model)
    start=m.begin4-121
    # Reach the requested yaw before final jaw closure. Undo it only after
    # the template enters arm retreat, restoring K by the end of that phase.
    finish=int(np.flatnonzero(m.nav.phases==8)[0])
    withdraw=int(np.flatnonzero(m.nav.phases==7)[0])
    assert 0<start<m.begin4<m.begin6<withdraw<finish<len(m.original)-1
    frames=np.arange(start,finish+1)
    q0=m.off+m.scale*m.original[frames,2:8]
    path=q0.copy()
    prev=np.zeros(6)
    pe,ae,achieved=[],[],[]
    jp=np.zeros((3,model.nv))
    jr=np.zeros_like(jp)
    lo,hi=ik.bounds.T
    for k,i in enumerate(frames):
        frac=rise[min(k,len(rise)-1)]*ease((finish-i)/(finish-withdraw))
        theta=np.deg2rad(angle*frac)
        d.qpos[:]=m.nominal[i]
        d.qpos[ik.q]=q0[k]
        mj.mj_kinematics(model,d)
        p=d.site_xpos[ik.site].copy()
        rot=d.site_xmat[ik.site].reshape(3,3).copy()
        target=Rotation.from_rotvec([0.,0.,theta]).as_matrix()@rot
        # Regular adds K's fixed pad preload along the rotated approach axis.
        # Offset its change so the effective target centre remains on K's path.
        ramp=np.clip(min((i-m.begin)/50.,(m.end+55-i)/55.),0.,1.)
        pad=m.mag*ramp*ramp*(3.-2.*ramp)*(1. if m.side=='pull' else -1.)
        p+=pad*(direction(rot)-direction(target))
        if theta:
            q=np.clip(q0[k]+prev,lo,hi)
            for _ in range(16):
                d.qpos[ik.q]=q
                mj.mj_kinematics(model,d)
                mj.mj_comPos(model,d)
                ep=p-d.site_xpos[ik.site]
                er=Rotation.from_matrix(target@d.site_xmat[ik.site].reshape(3,3).T).as_rotvec()
                if np.linalg.norm(ep)<1e-9 and np.linalg.norm(er)<1e-8: break
                mj.mj_jacSite(model,d,jp,jr,ik.site)
                J=np.vstack((jp[:,ik.v],.2*jr[:,ik.v]))
                dq=J.T@np.linalg.solve(J@J.T+1.e-9*np.eye(6),np.r_[ep,.2*er])
                q=np.clip(q+np.clip(dq,-.08,.08),lo,hi)
            path[k]=q
            prev=q-q0[k]
        # Verify in the actual precision of the normalized policy template.
        uq=((path[k]-m.off)/m.scale).astype(m.original.dtype)
        path[k]=m.off+m.scale*uq
        d.qpos[ik.q]=path[k]
        mj.mj_kinematics(model,d)
        actual=d.site_xmat[ik.site].reshape(3,3)
        pe.append(float(np.linalg.norm(d.site_xpos[ik.site]-p+pad*(direction(actual)-direction(target)))))
        ae.append(float(Rotation.from_matrix(target@actual.T).magnitude()))
        achieved.append(float(np.rad2deg(Rotation.from_matrix(actual@rot.T).as_rotvec()[2])))
    margin=np.minimum(path-lo,hi-path)
    step=abs(np.diff(path,axis=0))
    summary=dict(angle_deg=angle,first_index=int(start),withdraw_index=withdraw,finish_index=finish,
                 peak_position_error_mm=1000*max(pe),peak_orientation_error_rad=max(ae),
                 joint_margin_rad=float(margin.min()),joint_margin_each_rad=margin.min(0).tolist(),
                 peak_joint_step_rad=float(step.max()),peak_joint_step_each_rad=step.max(0).tolist(),
                 step_over_028=int((step>.028).any(1).sum()),peak_seed_change_rad=float(abs(path-q0).max()),
                 achieved_at_open_deg=achieved[121],at_open_tip_error_mm=1000*pe[121])
    summary['ok']=bool(np.isfinite(path).all() and margin.min()>=0. and step.max()<=.028
                       and max(pe)<2.e-5 and max(ae)<2.e-4)
    return frames,path,summary


def solve(m,angle):
    # Near the wrist singularity, a constant yaw speed need not give a bounded
    # joint speed. Parameterize the rise by accumulated peak joint excursion.
    # Preserve every K target position at its own original index on every solve.
    count=111
    rise=np.array([ease(i/count) for i in range(count+1)])
    for attempt in range(3):
        frames,path,summary=_solve(m,angle,rise)
        if summary['peak_joint_step_rad']<=.0265: break
        baseline=m.off+m.scale*m.original[frames[:count+1],2:8]
        dq=path[:count+1]-baseline
        arc=np.r_[0.,np.cumsum(np.max(abs(np.diff(dq,axis=0)),axis=1))]
        if arc[-1]<1.e-10: break
        grid=np.arange(count)+.5
        velocity=np.array([ease(min(t,count-t)/14.) for t in grid])
        progress=np.r_[0.,np.cumsum(velocity)]
        rise=np.interp(arc[-1]*progress/progress[-1],arc,rise)
        rise[0],rise[-1]=0.,1.
    summary['path_iterations']=attempt+1
    return frames[1:-1],path[1:-1],summary


def apply(m,angle_degrees):
    """One call per actor, after the template is built, before any changed action."""
    angle=float(angle_degrees)
    assert np.isfinite(angle)
    if angle==0: return dict(ok=True,angle_deg=0.,installed=False)
    assert not getattr(m,'yaw_seed_installed',False)
    frames,path,report=solve(m,angle)
    report['installed']=False
    if not report['ok']: return report
    assert int(m.nav.obs.cursor)<=int(frames[0])
    u=(path-m.off)/m.scale
    assert np.max(abs(u))<=1.+1e-8
    for ref in (m.original,m.nav.ref):
        ref[frames,2:8]=u
    for poses in (m.nominal,m.ref):
        poses[np.ix_(frames,m.ik.q)]=path
    m.yaw_seed_installed=True
    report['installed']=True
    return report
