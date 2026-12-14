"""I06. Reference-level arm/body allocation. Wheel stabilization stays under P6."""
import numpy as np
from feedback import crossmat
RATE=np.array([.00011,.00015,.00015])
BOUND=np.array([.0017,.0026,.0020])

class Allocator:
    def __init__(self,mode):
        self.mode=mode
        self.prev=None
        self.pose=np.zeros(3)
        self.motion=np.zeros(3)
        self.pending=0.
        self.projected=0.

    def allocate(self,obs,t,n,request,lever,rotation,reach,load,risk):
        # height, pitch, roll at fixed contact lever in local body frame
        H=rotation@np.column_stack(([0.,0.,1.],-crossmat(lever)[:,1],-crossmat(lever)[:,0]))
        if self.prev is not None:
            pos,R,L=self.prev
            delta=obs.base-pos+(rotation-R)@L
            self.motion+=.35*(delta-self.motion)
        self.prev=(obs.base.copy(),rotation.copy(),lever.copy())
        if self.mode=='A':return request
        # Work-space cost of arm residual u - H b. The metric favors joints close to limits.
        cost=np.eye(3)
        need=float(np.clip(-load/3.5,0,1))
        target=request.copy()
        feedback=self.mode not in ('B','C','ellipse','no_return')
        if self.mode=='B':
            target+=.0006*t
        elif self.mode=='C':
            target+=t*(.0008*need+.00035*np.clip(1-reach.capability/.06,0,1))
        elif self.mode=='ellipse':
            Q=reach.inverse.T@reach.inverse
            cost+=Q/max(1.,np.linalg.norm(Q))
            target+=t*.0008*need
        else:
            # Weight task directions by *separate* remaining reserves. The support
            # and gripper checks remain the responsibility of the physical judge.
            inv=reach.inverse/np.maximum(.03,reach.free[:,None])
            Q=inv.T@inv
            shortage=.012/(.012+reach.forward)
            stop=.012/(.012+reach.retract)
            cost+=1.6*Q/max(1.,np.linalg.norm(Q))+(shortage+.6*need)*np.outer(t,t)
            target+=t*(.00095*need+.00075*(shortage-stop)-.00045*risk)
            if self.mode not in ('no_delay','no_return'):
                target-=t*np.clip(self.pending,-.0004,.0004)
        lhs=H.T@cost@H+np.diag([.24,.10,.10])
        desired=np.linalg.solve(lhs,H.T@cost@target)
        inc=np.clip(np.clip(desired,-BOUND,BOUND)-self.pose,-RATE,RATE)
        self.pose+=inc
        # Upstream IK already tracks a world pose. Subtract only transient uncompensated
        # transport (next 10 ms), never the accumulated body displacement again.
        self.projected=float(t@self.motion)
        self.pending=.74*self.pending+float(t@(H@inc))-.26*self.projected
        if not feedback:return request
        comp=.5*self.motion
        if self.mode!='no_delay':comp=comp+.32*np.clip(self.pending,-.00035,.00035)*t
        return request-np.clip(comp,-.00019,.00019)

    def exit(self):
        self.pose+=np.clip(-self.pose,-RATE,RATE)

