"""Bounded force-response probes for P6. Not a complete WBC, observer or device driver."""
import numpy as np


def crossmat(p):
    x,y,z=p
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def estimate(j,tau):
    """Approximate external force from PD error, assuming nominal bias compensation.
    Ignores accelerations, pad couples and individual finger forces.
    """
    # tau is the average residual over the completed interval.
    return np.linalg.solve(j@j.T+.015**2*np.eye(3),j@tau)


class Feedback:
    """No mass, friction, profile, onset, true load or physical root argument."""
    def __init__(self,law):
        self.arm=law in ("arm","both")
        self.body=law in ("body","both")
        self.force=np.zeros(3)
        self.shift=np.zeros(3)
        self.pose=np.zeros(3)
        self.peak_shift=0.
        self.peak_pose=np.zeros(3)

    def advance(self,measurement,enabled,lever,rotation):
        self.force+=.35*(measurement-self.force)
        f=self.force if enabled else np.zeros(3)
        # Dissipative-direction response to force on the hand. The P6 nominal
        # position controller remains in place and is explicitly privileged.
        requested=.00026*f
        requested*=min(1.,.00115/max(np.linalg.norm(requested),1.e-12))
        arm_target=requested if self.arm else np.zeros(3)
        self.shift+=np.clip(arm_target-self.shift,-.000085,.000085)
        # Solve for height, pitch, roll in reference space. Columns convert
        # a small base displacement into linear motion of the TCP.
        body_target=np.zeros(3)
        if self.body:
            H=np.column_stack(([0.,0.,1.],-crossmat(lever)[:,1],-crossmat(lever)[:,0]))
            desired=rotation.T@(.00065*f)
            body_target=np.linalg.solve(H.T@H+np.diag([.14,.09,.09]),H.T@desired)
            body_target=np.clip(body_target,[-.002,-.003,-.002],[.002,.003,.002])
        self.pose+=np.clip(body_target-self.pose,[-.00013,-.00016,-.00016],[.00013,.00016,.00016])
        self.peak_shift=max(self.peak_shift,float(np.linalg.norm(self.shift)))
        self.peak_pose=np.maximum(self.peak_pose,np.abs(self.pose))


