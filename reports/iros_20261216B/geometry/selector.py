"""Pure NumPy local screen. Returns rankings, never issues commands.

World and body use SI. J is the 6x6 arm-only geometric Jacobian at the TCP
relative to a motionless body, world rows ordered [linear; angular].
Actions are average signed rates over a short horizon, not setpoints to step to.
"""
import math
import numpy as np

T = .50
RATE = .25
CORRECTION = .0035
RAD = math.pi/180


def action_set(push):
    # Signed body forward [m/s], heave [m/s], local pitch and world yaw [rad/s].
    direction = 1 if push else -1
    template = [
        ('park',0,0,0,0),('roll',6,0,0,0),('opposite',-6,0,0,0),
        ('up',0,1.5,0,0),('down',0,-1.5,0,0),('nose+',0,0,.15,0),
        ('nose-',0,0,-.15,0),('rollUp',6,1.5,0,0),('rollDown',6,-1.5,0,0),
        ('rollPitch+',6,0,.15,0),('rollPitch-',6,0,-.15,0),
        ('rollYaw+',6,0,0,.4),('rollYaw-',6,0,0,-.4)]
    return [a[0] for a in template], np.asarray([[direction*x/1000,z/1000,p*RAD,y*RAD]
                                                for _,x,z,p,y in template])


def tangent(theta,push):
    """True hinge geometry in this benchmark. Replace with estimated unit tangent offboard."""
    x=.095 if push else -.095
    y=.724
    a=math.cos(theta)
    b=math.sin(theta)
    radius=math.hypot(x,y)
    return np.array([-x*b-y*a,x*a-y*b,0.])/radius,radius


def conflict(t,z,depth_step,remaining_gap):
    """Local exact-progress bound with fixed tool attitude and a Euclidean displacement budget.

    Return feasible absolute extra axial displacement at unchanged tangential tracking
    and minimum tangential disturbance required if the specified axial motion is mandatory.
    """
    c=float(np.clip(np.dot(t,z),-1.,1.))
    s=math.sqrt(max(0.,1.-c*c))
    d=abs(depth_step)
    h=max(0.,remaining_gap)
    if h<d:
        return h*s,math.inf
    return h*s,max(0.,abs(c)*d-s*math.sqrt(max(0.,h*h-d*d)))


def rank_local(q,lo,hi,J,body_R,arm_world,z,t,radius,progress_rad_s,tool_omega,actions,
               dt=T,correction=CORRECTION,rate_limit=RATE,padding=0.):
    """Short horizon, projected arm velocity and position box for all signed corrections.

    arm_world = TCP position minus body origin, in the world frame.
    progress_rad_s = supplied desired arc rate, tool_omega = desired world angular velocity.
    Caller must prefilter for wheel rate, acceleration, prior history, stability and clearance.
    No claim of contact, torque, dynamics or collision feasibility is implied.
    """
    q,lo,hi,J,B,r,z,t,u=[np.asarray(x,float) for x in (q,lo,hi,J,body_R,arm_world,z,t,actions)]
    if not (dt>0 and np.all(np.asarray(rate_limit)>0) and radius>0 and padding>=0 and correction>=0):
        raise ValueError('invalid limits')
    if not (np.isfinite(J).all() and np.isfinite(q).all() and np.isfinite(u).all()):
        raise ValueError('nonfinite inputs')
    if abs(np.linalg.norm(t)-1.)>1.e-6 or abs(np.linalg.norm(z)-1.)>1.e-6:
        raise ValueError('unit directions required')
    if np.linalg.cond(J)>1.e7:
        raise ValueError('near singular, obtain a constrained solution')
    heading=B[:,0].copy()
    heading[2]=0.
    heading/=np.linalg.norm(heading)
    vertical=np.array([0.,0.,1.])
    omega=u[:,2:3]*B[:,1]+u[:,3:4]*vertical
    v=u[:,0:1]*heading+u[:,1:2]*vertical+np.cross(omega,r)
    nominal=np.column_stack([radius*progress_rad_s*t-v, np.asarray(tool_omega)-omega])
    correction_twist=np.r_[z*correction,np.zeros(3)]
    solution=np.linalg.solve(J,np.vstack([nominal,correction_twist]).T).T
    center,spread=solution[:-1],abs(solution[-1])
    lower=np.maximum(-np.asarray(rate_limit), (lo+padding-q)/dt)
    upper=np.minimum(np.asarray(rate_limit), (hi-padding-q)/dt)
    safe=np.all((center-spread>=lower)&(center+spread<=upper),axis=1)
    margin=np.minimum(q+dt*center-lo,hi-q-dt*center).min(axis=1)
    required=(abs(center)+spread).max(axis=1)
    feasible=np.flatnonzero(safe)
    return dict(safe=safe,required=required,margin=margin,center=center,signed=solution[-1],
                best=int(feasible[np.argmin(required[feasible])]) if len(feasible) else None)


def rot(x,y=False):
    c,s,o=np.cos(x),np.sin(x),np.zeros_like(x)
    vals=(c,o,s,o,o+1,o,-s,o,c) if y else (c,-s,o,s,c,o,o,o,o+1)
    return np.stack(vals,-1).reshape(*np.shape(x),3,3)


def mv(A,x):
    return np.matmul(A,x[...,None])[...,0]


def arm_model(g):
    """Make a vectorized body-frame FK callable from baseline_geometry constants."""
    def fk(q):
        xyz=g.base
        R=np.eye(3)
        angles=g.static@rot(q)
        points=[]
        axes=[]
        for j in range(6):
            xyz=xyz+mv(R,g.offset[j])
            R=R@angles[...,j,:,:]
            points.append(np.broadcast_to(xyz,q.shape[:-1]+(3,)))
            axes.append(R[...,2])
        p=xyz+mv(R,g.tip)
        z=np.stack(axes,-2)
        J=np.concatenate([np.cross(z,p[...,None,:]-np.stack(points,-2)),z],-1)
        return p,R,J.swapaxes(-1,-2)
    return fk


def refine(q,lo,hi,body_R,t,radius,speed,wz,actions,local,fk,dt=T,correction=CORRECTION,
           rate_limit=RATE,padding=0.):
    """One Newton correction per signed depth target, per action, at half and full horizon.
    wz = nominal tool yaw rate around world Z. This model uses the frozen starting tool axis.
    Results remain kinematic. Do not bypass clearance, support, contact or dynamic checks.
    """
    B=np.asarray(body_R,float)
    u=np.asarray(actions,float)
    p,A,_=fk(q)
    O=B@A
    t=np.asarray(t,float)
    arm=B@p
    lever=np.array([t[1],-t[0],0.])*radius
    yaw=np.arctan2(B[1,0],B[0,0])
    signs=np.array([-1.,0.,1.])
    velocity=local['center'][:,None]+signs[None,:,None]*local['signed']
    previous=q
    need=np.zeros(len(u))
    allowed=np.ones(len(u),bool)
    leftover=np.full(len(u),np.inf)
    for h in (dt/2,dt):
        a=u[:,3]*h
        psi=yaw+a*.5
        ds=u[:,0]*h*np.sinc(a/(2*np.pi))
        dx=np.stack([ds*np.cos(psi),ds*np.sin(psi),u[:,1]*h],-1)
        B1=rot(a)@B@rot(h*u[:,2],True)
        target=arm+rot(h*speed)@lever-lever+(correction*h*signs[:,None])*O[:,2]
        Bt=B1.swapaxes(-1,-2)
        desired=mv(Bt[:,None],target[None]-dx[:,None])
        orientation=Bt@rot(wz*h)@O
        lin=q+h*velocity
        p1,R1,J=fk(lin)
        d=orientation[:,None]@R1.swapaxes(-1,-2)
        axis=.5*np.stack([d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],d[...,1,0]-d[...,0,1]],-1)
        residual=np.concatenate([desired-p1,axis],-1)
        corrected=lin+np.linalg.solve(J,residual[...,None])[...,0]
        rates=np.abs(corrected-previous)/(dt/2)
        need=np.maximum(need,rates.max((1,2)))
        allowed&=(rates<=rate_limit).all((1,2))
        leftover=np.minimum(leftover,np.minimum(corrected-lo,hi-corrected).min((1,2)))
        previous=corrected
    allowed&=leftover>=padding
    legal=np.flatnonzero(allowed)
    return dict(required=need,margin=leftover,safe=allowed,
                best=int(legal[np.argmin(need[legal])]) if len(legal) else None)
