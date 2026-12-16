"""High resistance pull, secondary development only. All inputs are completed samples."""
from reseat import Reseat,ramp,slew
import numpy as np
class MidArc(Reseat):
    def __init__(self,c):
        super().__init__(c)
        self.law=c['middle']
        self.target_y=self.target_z=self.tangent=0.
        self.peak=np.zeros(3)
        self.extra_pulses=0
        self.first=None
    def goal(self,phase,xy,yaw,theta,goal):
        o=self.law
        # Intervention starts only after the baseline's 16 completed re-seatings.
        if (phase=='open' and self.latched and self.count==16 and self.step0<0 and
            self.contact_z>2.45 and self.angle<46. and self.extra_pulses<o['cycles']):
            self.extra_pulses+=1
            self.step0=self.k
        moved=super().goal(phase,xy,yaw,theta,goal)
        gain=0.
        if phase=='open' and self.latched and self.count>=16:
            # The same window across conditions. Work only near mid-arc in slow motion.
            window=ramp((self.angle-26.)/4.)*(1.-ramp((self.angle-42.)/6.))
            low=ramp((1.55-self.da)/1.10)
            gain=window*(.25+.75*low)
            if self.first is None and gain>0:self.first=self._stamp()
        # Reduce secondary traction in proportion to axial re-seating.
        coupling=1.-.6*ramp(self.depth/3.5)
        self.target_y=slew(self.target_y,gain*coupling*o['side'],2.5)
        self.target_z=slew(self.target_z,gain*o['press']*ramp((self.contact_z-2.)/1.4),3.)
        self.tangent=slew(self.tangent,gain*coupling*o['tangent'],2.)
        self.peak=np.maximum(self.peak,[self.target_y,self.target_z,self.tangent])
        return moved
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase=='open' and (self.target_y or self.target_z or self.tangent):
            d=p[:2]-[1.5,-.425]
            t=np.r_[-d[1],d[0],0.]/np.linalg.norm(d)
            p=p+.001*(self.target_z*R[:,2]-self.target_y*R[:,1]+self.tangent*t)
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r.update(midarc=dict(first=self.first,extra_pulses=self.extra_pulses,peak_mm=self.peak.tolist()))
        return r
