"""I04 outer-loop admittance, I05 allocation. SI. Only the extra reference is budgeted."""
import numpy as np
DT=.02

def blend(t,n,risk,last):
    # Symmetric soft routing of compliance vs. position. Force does not directly set motor torque.
    # Two nearby possible normals compete with the nominal tangent. AS+SA=2C.
    a=np.eye(3)*.6
    c=.6*last
    for sign in (-1.,1.):
        u=n+sign*(.06+.1*risk)*t
        p=np.outer(u,u)/np.dot(u,u)
        alpha,beta=.9+.7*risk,1.2-.5*risk
        a+=alpha*p+beta*(np.eye(3)-p)
        c+=alpha*p
    z=np.array([0.,0.,1.])
    p=np.outer(z,z)
    a+=.7*p
    c+=.7*p
    # Along the tangent give up progress to reduce high load and rapid assistance.
    p=np.outer(t,t)
    a+=2.7*risk*p
    c+=2.7*risk*p
    val,Q=np.linalg.eigh(a)
    return Q@(2*(Q.T@c@Q)/(val[:,None]+val[None,:]))@Q.T

class Admittance:
    def __init__(self,variable=True,hybrid=True):
        self.variable=variable
        self.hybrid=hybrid
        self.progress=0.
        self.previous=0.
        self.energy=.012
        self.x=np.zeros(3)
        self.vel=np.zeros(3)
        self.S=np.eye(3)*.35
        self.change=0.
        self.risk=0.

    def advance(self,f,t,speed,enabled):
        ft=float(f@t)
        self.change=ft-self.previous
        self.previous=ft
        self.risk=float(np.clip(max((np.linalg.norm(f)-3.55)/1.45,
                                    (ft-.35)/1.45,(speed-.028)/.02),0,1))
        # Unload only a previously resisting contact. Do not treat a first contact as release.
        unload=self.variable and self.change>.38 and ft-self.change<-.8
        lag=np.clip((.020-speed)/.017,0,1)
        if not enabled:self.progress*=.6
        elif unload or speed>.035 or self.risk>.72:self.progress*=.46
        elif ft<-.55 and speed<.020:
            self.progress=min(.00175,self.progress+.000055*lag)
        else:self.progress*=.965
        # Implicit virtual spring/damper (extra displacement in world frame).
        k=3400. if not self.variable else 3800.-1100.*self.risk
        damping=55. if not self.variable else 38.+55.*self.risk+70.*unload
        mass=.5
        self.vel=(mass*self.vel+DT*(f-k*self.x))/(mass+DT*damping+DT**2*k)
        self.x+=DT*self.vel
        n=np.array([t[1],-t[0],0.])
        self.S=blend(t,n,self.risk,self.S) if self.hybrid else np.outer(n,n)+.3*np.diag([0.,0.,1.])
        # Complementary position/force allocation on a single Cartesian reference.
        adv=t*(self.progress*(1-self.risk)-.00035*max(0.,(speed-.027)/.025))
        return (np.eye(3)-self.S)@adv+self.S@self.x

    def budget(self,prev,desired,f):
        delta=desired-prev
        work=-float(f@delta)
        if work>self.energy:
            delta*=self.energy/max(work,1.e-12)
            work=self.energy
        self.energy=float(np.clip(self.energy-max(0.,work)+.6*max(0.,-work),0.,.012))
        return prev+delta

