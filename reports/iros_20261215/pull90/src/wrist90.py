"""Wrist schedule and closing force sweeps. No change to P6 limits or evaluation."""
from p90 import *
import p90
EXT=FILES+['src/wrist90.py']
class Wrist(Trial):
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        o=self.opt
        if phase not in ('open','hold','release','retreat_arm') or not o:return p,R
        # angle in degrees. Turn with bar initially, then return to the reachable P6 final attitude.
        start=o.get('fade',24.)
        stop=o.get('end',52.)
        gain=self.g*(1-ramp((a-start)/(stop-start)))
        dy=gain*o.get('sync',0.)*min(a,o.get('cap',22.))
        if dy:R=Rotation.from_euler('z',dy,degrees=True).as_matrix()@R
        return p,R
    def goal(self,phase,xy,yaw,theta,goal):
        val=super().goal(phase,xy,yaw,theta,goal)
        if self.opt.get('gripfade') and phase=='open':
            self.g*=1-ramp((theta-32.)/20.)
        return val
def init(cls=Wrist):
    guard();install(cls)
    p6=engine.pilot.configure(ROOT/'shadow')
    A=p6.Arm
    class Variant(A):
        def update(self,data,phase,*args,**kw):
            if phase=='open' and self.phase!='open':
                o=p90.current.opt
                self.cfg['angle_rate_deg_s']=o.get('speed',1.8)
                self.cfg['angle_lead_deg']=o.get('lead',.4)
            return super().update(data,phase,*args,**kw)
    p6.Arm=Variant
if __name__=='__main__':
    with restrict():
        init()
        candidates=[
            dict(sync=7/6),dict(sync=7/6,pinch=3),dict(sync=1.5,cap=20),
            dict(sync=1.15,cap=26,pinch=4,early=.42),dict(pinch=-2),dict(pinch=-3,depth=.35),
            dict(sync=1.3,cap=19,pinch=-2),dict(sync=1.2,cap=17,fade=18,end=45,speed=2.5),
            dict(sync=1.5,cap=18,speed=3.,pinch=4),dict(speed=3.,pinch=5),dict(sync=.65,pinch=4),
            dict(sync=1.35,cap=20,fade=19,end=52,pinch=3,speed=3.6,early=.42,gripfade=True)]
        rows=runset('wrist',[make('wr%02d'%i,o) for i,o in enumerate(candidates)],EXT)
        check('wrist',rows)
