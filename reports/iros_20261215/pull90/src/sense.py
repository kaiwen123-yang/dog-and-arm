"""I01. Full floating-base inertia on arm rows, no constraint or contact truth in input."""
from collections import deque
import numpy as np
import mujoco as mj
from feedback import estimate

ARM=slice(22,28)
def dynamics_force(j,inertia,bias,passive,actuation):
    return estimate(j,inertia+bias-passive-actuation)

class MomentumWindow:
    # Model terms use the simulator's calibrated robot. They are privileged proprioceptive
    # proxies until a motor model and base observer are validated on the real platform.
    def __init__(self,model):
        self.samples=deque(maxlen=10)
        self.mass_acc=np.empty(model.nv)
        self.jac=np.empty((3,model.nv))
        self.site=model.site("p4_grasp").id

    def integrate(self,m,d,v0):
        # Implicitfast: acceleration is estimated from velocities, not read from solver.
        # Only robot columns are used. Hinge is a separate passive body.
        acc=(d.qvel-v0)/m.opt.timestep
        acc[-1]=0.
        mj.mj_mulM(m,d,self.mass_acc,acc)
        mj.mj_jacSite(m,d,self.jac,None,self.site)
        f=dynamics_force(self.jac[:,ARM],self.mass_acc[ARM],d.qfrc_bias[ARM],
                         d.qfrc_passive[ARM],d.qfrc_actuator[ARM])
        self.samples.append(f)

    def value(self):
        assert len(self.samples)==10
        return np.mean(self.samples,axis=0)

def tokens(q,v,velocity,proxy,dyn):
    # 8 x 6 per 20 ms. 4 leg groups, base, arm, force pair, TCP/jaws.
    x=np.empty((8,6),dtype=np.float32)
    for i in range(4):
        x[i,:3]=q[7+i*4:10+i*4]
        x[i,3:]=v[6+i*4:9+i*4]
    x[4]=v[:6]
    x[5]=v[22:28]
    x[6,:3]=proxy
    x[6,3:]=dyn
    x[7,:3]=velocity
    x[7,3:]=[q[29]-q[30],v[28],v[29]]
    return x

