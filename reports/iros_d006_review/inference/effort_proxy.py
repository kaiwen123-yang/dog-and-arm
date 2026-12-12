"""Body-frame arm endpoint reaction proxy. No plant, robot state or judge access.
The model is quasi-static and assumes native bias compensation. SI, rad.
"""
import numpy as np
from depth_pose import _JOINTS, _FIXED


KP=np.array([300.,350.,300.,80.,60.,40.])
KD=np.array([25.,30.,25.,6.,5.,3.])
LO=np.array([-2.6179938,0.,-2.9670597,-2.3561944,-1.5620696,-2.9670597])
HI=np.array([2.6179938,3.1415926,0.,2.3561944,1.5620696,2.9670597])
OFF=(LO+HI)*.5
SCALE=(HI-LO)*.5


def tcp_jacobian(q):
    """q[...,6] in rad -> P4 TCP in M1 frame, Jv[...,3,6] and Jw[...,3,6]."""
    q=np.asarray(q,dtype=float)
    if q.shape[-1]!=6:
        raise ValueError('six arm joint positions required')
    t=np.zeros(q.shape[:-1]+(3,))
    r=np.broadcast_to(np.eye(3),q.shape[:-1]+(3,3))
    positions=[];axes=[]
    for i,(d,R) in enumerate(zip(_JOINTS,_FIXED)):
        t=t+r@d
        positions.append(t)
        base=r@R
        axes.append(base[...,2])
        c=np.cos(q[...,i]);s=np.sin(q[...,i])
        turn=np.zeros_like(base)
        turn[...,0,0]=c;turn[...,1,1]=c;turn[...,2,2]=1.
        turn[...,1,0]=s;turn[...,0,1]=-s
        r=base@turn
    # link 6 to gripper origin 4.5 mm, then p4_grasp 115 mm
    t=t+.1195*r[...,2]
    jw=np.stack(axes,axis=-2)
    jv=np.cross(jw,t[...,None,:]-np.stack(positions,axis=-2))
    return t,jv.swapaxes(-2,-1),jw.swapaxes(-2,-1)


def residual(q,v,applied):
    """q,v are current encoder values. applied is PREVIOUS normalized arm target."""
    q=np.asarray(q,dtype=float);v=np.asarray(v,dtype=float)
    applied=np.asarray(applied,dtype=float)
    if q.shape!=v.shape or q.shape!=applied.shape or q.shape[-1]!=6:
        raise ValueError('need aligned six-channel q,v and previous commands')
    ref=OFF+SCALE*applied
    return (q-.002*v-ref)*KP+v*KD


def force_fit(jv,tau,eps=.015):
    """Ridge fit of a TCP point force, external action on robot in body N."""
    gram=jv@jv.swapaxes(-2,-1)
    force=np.linalg.solve(gram+(eps*eps)*np.eye(3),jv@tau[...,None])[...,0]
    mismatch=(jv.swapaxes(-2,-1)@force[...,None])[...,0]-tau
    return force,np.linalg.norm(mismatch,axis=-1)
