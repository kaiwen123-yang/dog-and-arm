"""I03. Linearized, rate-limited extra Cartesian correction with fixed tool orientation.
The nominal P6 IK still verifies the nonlinear pose at its 10 ms cadence."""
import numpy as np

def arc(position):
    # Known hinge placement in the P6 scene, direction from current robot FK.
    x,y=position[0]-1.5,position[1]+.425
    norm=max(.1,np.hypot(x,y))
    return np.array([-y,x,0.])/norm,np.array([x,y,0.])/norm

class Corridor:
    def __init__(self,obs,t,n):
        j=obs.j
        self.inverse=np.linalg.pinv(j,rcond=1e-5)[:,:3]
        self.residual=j@self.inverse-np.eye(6)[:,:3]
        q,v=obs.q[23:29],obs.v[22:28]
        hi,lo=obs.limits[:,1]-q,q-obs.limits[:,0]
        self.free=np.minimum(hi,lo)
        # Extra motion ramps in 120 ms. Nominal velocity decays over an 80 ms window.
        # Protect the same 6-vector at 3 future times against rate and position limits.
        self.plus=np.full(6,np.inf)
        self.minus=np.full(6,np.inf)
        for tsec in (.04,.08,.12):
            alpha=tsec/.12
            travel=v*(.08*(1-np.exp(-tsec/.08)))
            maxdq=1.4*tsec
            self.plus=np.minimum(self.plus,np.minimum(hi-travel,maxdq-travel)/alpha)
            self.minus=np.minimum(self.minus,np.minimum(lo+travel,maxdq+travel)/alpha)
        self.plus=np.maximum(0,self.plus)
        self.minus=np.maximum(0,self.minus)
        self.forward=self.distance(t)
        self.retract=self.distance(-t)
        self.lateral=min(self.distance(n),self.distance(-n))
        self.capability=float(abs(np.linalg.det(j)))

    def distance(self,d):
        if np.linalg.norm(self.residual@d)>1.e-4:return 0.
        dq=self.inverse@d
        allow=np.where(dq>=0,self.plus,self.minus)
        ratios=np.divide(allow,np.abs(dq),out=np.full_like(allow,np.inf),where=np.abs(dq)>1.e-10)
        return float(min(.15,ratios.min()))

    def clip(self,x):
        length=np.linalg.norm(x)
        if length<1.e-12:return x
        return x*min(1.,self.distance(x/length)/length)

def corridor(obs,t,n):return Corridor(obs,t,n)

