"""D006 native actuator references. Only nominal calibration and causal demands."""
import numpy as np
import mujoco as mj
from body_control import Body as Prior

LIMITS=np.array([.006, .010, .008])          # m, rad, rad
SLEW=np.array([.00030, .00048, .00040])    # maximum change per 20 ms tick


class Body(Prior):
    """Keep the 69-column D005 record layout, with roll logged separately.

    +Z raises the chassis, +Y pitch lowers the nose, +X roll lifts the left side.
    The original wheel and stance-yaw executor still handles yaw.
    """
    def __init__(self,w):
        super().__init__(w)
        m,mp=w.m,w.writer.mapping
        d=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,m.key('home').id)
        mj.mj_forward(m,d)
        r=m.body('m1_base_link').id
        R=d.xmat[r].reshape(3,3)
        jr=np.empty((3,m.nv))
        roll=np.empty(12)
        for i in range(4):
            sel=slice(3*i,3*i+3)
            j=m.joint(mp.names[12+i])
            point=d.xanchor[j.id]-.096*R[:,2]
            _,y,z=R.T @ (point-d.xpos[r])
            mj.mj_jac(m,d,jr,None,point,int(j.bodyid[0]))
            roll[sel]=np.linalg.solve(R.T@jr[:,mp.dof[sel]], [0.,z,-y])
        self.legacy=self.gains.copy()
        self.gains=np.column_stack((self.gains,roll))
        self.roll=0.

    def set(self,dz_m,pitch_rad,roll_rad=0.):
        target=np.asarray([dz_m,pitch_rad,roll_rad],dtype=float)
        assert target.shape==(3,) and np.all(np.isfinite(target))
        assert np.all(abs(target)<=LIMITS+1.e-12)
        self.request=target[:2].copy()
        self.roll=float(roll_rad)
        # Preserve the old arithmetic in zero-roll arms of paired experiments.
        self.delta=self.legacy@self.request if not self.roll else self.gains@target


class Allocator:
    """Bounded request and short causal filter. Advance even during release.

    For a full-amplitude one-sided step to zero, allow 25 policy ticks for the
    command to settle. Opposite full-scale reversals need up to 46 ticks.
    """
    def __init__(self):
        self.state=np.zeros(3)
        self.history=np.zeros((5,3))
        self.applied=np.zeros(3)
        self.clips=0
        self.limited=0

    def step(self,target):
        x=np.asarray(target,dtype=float)
        if x.shape==(2,):
            x=np.r_[x,0.]
        assert x.shape==(3,) and np.all(np.isfinite(x))
        self.clips+=int(np.any(abs(x)>LIMITS+1.e-12))
        error=np.clip(x,-LIMITS,LIMITS)-self.state
        self.limited+=int(np.any(abs(error)>SLEW+1.e-12))
        self.state+=np.clip(error,-SLEW,SLEW)
        self.history[:-1]=self.history[1:].copy()
        self.history[-1]=self.state
        # Two three-sample trailing averages. Fixed 40 ms group delay.
        y=np.array([1.,2.,3.,2.,1.])@self.history/9.
        assert np.all(abs(y-self.applied)<=SLEW+1.e-12)
        self.applied=y
        return y.copy()

    def offset(self,point_body_m):
        """First-order passive hand displacement. Diagnostic, not another IK correction."""
        x,y,z=np.asarray(point_body_m,dtype=float)
        h,p,r=self.applied
        return np.array([p*z,-r*z,h+r*y-p*x])
