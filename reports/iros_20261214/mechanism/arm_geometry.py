"""Differential kinematics on the four archived D006 histories. No control or physics.
Run in-repository or provide the local D006 inference directory as the first argument.
"""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent

def sensitivity(pt,J):
    """Illustrative relaxed static LP at one frozen geometry. NOT a predicted robot response."""
    inv=np.linalg.inv(J)
    block=inv[:,:3]
    u=block[np.argmax(np.linalg.norm(block,axis=1))]
    direction=u/np.linalg.norm(u)
    q=block@(.001*direction)
    # Body coordinates. Same +Y pitch and +X roll signs as posture_control.py.
    H=np.zeros((6,3))
    H[2,0]=1
    for col,axis in enumerate(([0,1,0],[1,0,0]),1):
        H[:3,col]=np.cross(axis,pt)
        H[3:,col]=axis
    K=inv@H
    out=dict(worst_body_frame_direction=direction.tolist(),arm_only=float(abs(q).max()))
    for tag,factor in [('first',1/9),('fifth',3)]:
        cap=factor*np.array([.00030,.00048,.00040])
        for dim in [2,3]:
            C=K[:,:dim]
            result=linprog(np.r_[np.zeros(dim),1.],
                  A_ub=np.c_[np.vstack([-C,C]),-np.ones(12)],b_ub=np.r_[-q,q],
                  bounds=[(-v,v) for v in cap[:dim]]+[(0,None)],method='highs')
            assert result.success
            b=result.x[:-1];a=q-C@b
            assert abs(np.max(abs(a))-result.fun)<1e-8
            assert np.linalg.norm(J@a+H[:,:dim]@b-np.r_[.001*direction,np.zeros(3)])<1e-9
            out[tag+str(dim)]=dict(arm_rad=float(result.fun),body=b.tolist())
    return out


def inspect(folder):
    sys.path.insert(0,str(folder))
    from effort_proxy import tcp_jacobian
    fn=folder/"observations.npz"
    b=fn.read_bytes()
    oid=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
    if oid!="69674878417a43b9720672c0863d80c72fb9f62a":
        raise ValueError("Unexpected example file")
    groups={}
    with np.load(fn,allow_pickle=False) as data:
        for k in sorted(x[:-7] for x in data.files if x.endswith(".sensor")):
            q=data[k+".sensor"][8:,16:22]
            points,Jv,Jw=tcp_jacobian(q)
            J=np.concatenate([Jv,Jw],axis=1)
            ranks=np.linalg.matrix_rank(J,tol=1e-8)
            assert ranks.min()==6
            # Maximum per-joint infinitesimal correction in rad/mm over all
            # unit translation directions, keeping the angular twist at zero.
            inv=np.linalg.inv(J)[:,:,:3]
            gain=np.linalg.norm(inv,axis=2).max(axis=1)*.001
            epsilon=1.e-6
            fd=np.stack([(tcp_jacobian(q+epsilon*d)[0]-tcp_jacobian(q-epsilon*d)[0])/(2*epsilon)
                         for d in np.eye(6)],axis=-1)
            diff=float(abs(fd-Jv).max())
            assert diff<1.e-7
            groups[k]=dict(n=len(q),rank6=int((ranks==6).sum()),
                           idealized_tests={str(i):sensitivity(points[i],J[i]) for i in (0,190)},
                           translation_jacobian_max_abs_error=diff,
                           worst_direction_rad_per_mm=dict(min=float(gain.min()),
                               median=float(np.median(gain)),max=float(gain.max()),
                               peak_sample=int(gain.argmax())))
    return dict(observation_blob=oid,rank_tol=1.e-8,groups=groups,simulation_steps=0)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1]/"iros_d006_review"/"inference"
    print(json.dumps(inspect(folder),indent=2))

