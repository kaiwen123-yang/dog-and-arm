"""Decision-boundary sensors for D prefix episodes that do not retain a full recording."""
import time
from learning.multimodal.sensors import CAMERA_STRIDE


class OnlineObservations:
    def __init__(self, sensors, policy_dt):
        self.sensors=sensors
        self.period=policy_dt*CAMERA_STRIDE
        self.stamp=None
        self.image=None
        self.image_wall_s=0.

    def observe(self,t,q,v,saved):
        p=self.sensors.proprio(q,v)
        obj=self.sensors.object_state(q,v)
        if self.stamp is None or t-self.stamp>=self.period-1e-9:
            begin=time.monotonic()
            self.image=self.sensors.image(q,v) if saved is None else saved
            self.image_wall_s+=time.monotonic()-begin
            self.stamp=t
        return p,self.image,self.stamp,obj
