"""20ms reaction force diagnostic. Uses native actuator gains and frozen link parameters."""
import numpy as np
from effort_proxy import _JOINTS,_FIXED,KP,KD,OFF,SCALE,tcp_jacobian,force_fit

# Frozen nominal local mass, inertia at COM and local COM offsets, SI.
# The flange, gripper and fingers are reduced to one link along joint 6.
_MASS=np.array([.71,1.16,.50,.38,.39,.55655408133])
_COM=np.array([[.00032,-.00041,-.00348],[.21852,-.00861,.00126],[-.01999,-.14808,-.00053],
               [.00013,-.00076,-.00394],[.00018,-.06104,-.00227],[0.,0.,.0383]])
_INERTIA=1.e-6*np.array([
    [[500.27,.78,6.26],[.78,408.79,4.62],[6.26,4.62,458.02]],
    [[1119.15,1829.2,192.33],[1829.2,67632.5,7.67],[192.33,7.67,67559.]],
    [[13476.08,1610.34,.66],[1610.34,463.77,1.62],[.66,1.62,13633.21]],
    [[178.44,.62,.67],[.62,189.14,4.08],[.67,4.08,146.13]],
    [[1723.18,2.59,.1],[2.59,179.36,9.90],[.1,9.90,1711.72]],
    [[855.,0.,0.],[0.,456.,0.],[0.,0.,590.]]])


def inertial(q,acc,alpha):
    """M_aa qdd + M_aw base angular acceleration. Fixed base translation approximation."""
    t=np.zeros(q.shape[:-1]+(3,))
    r=np.broadcast_to(np.eye(3),q.shape[:-1]+(3,3))
    positions=[];axes=[];centers=[];rot=[]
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
        centers.append(t+r@_COM[i])
        rot.append(r)
    centers=np.stack(centers,axis=-2);rot=np.stack(rot,axis=-3)
    jw=np.stack(axes,axis=-2)[...,None,:,:]*np.tri(6)[...,None]
    jv=np.cross(jw,centers[...,None,:]-np.stack(positions,axis=-2)[...,None,:,:])
    v_acc=(acc[...,None,:,None]*jv).sum(axis=-2)+np.cross(alpha[...,None,:],centers)
    omega=(acc[...,None,:,None]*jw).sum(axis=-2)+alpha[...,None,:]
    momentum=(rot@_INERTIA@rot.swapaxes(-1,-2)@omega[...,None])[...,0]
    inert=(jv*(_MASS[:,None]*v_acc)[...,None,:]+jw*momentum[...,None,:]).sum(axis=(-3,-1))
    return inert


def integrated(q0,v0,gyro0,q,v,gyro,prev2,prev,interpolated):
    """Inputs at t-20ms and t; prev2 and prev are applied normalized arm targets."""
    mid=(q0+q)*.5
    average=(q-q0)*50.
    u=OFF+SCALE*prev
    u=u+.45*(prev2-prev)*SCALE*np.asarray(interpolated)[...,None]
    nominal=KP*(mid-.001*average-u)+KD*average
    tau=nominal+inertial(mid,50.*(v-v0),50.*(gyro-gyro0))
    tcp,jv,jw=tcp_jacobian(mid)
    force,mis=force_fit(jv,tau)
    return tau,force,mis
