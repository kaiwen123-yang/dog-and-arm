"""Separate longitudinal and differential wheel control from coordinated leg yaw.
2 degrees of heading error measured relative to the original stationary heading as before.
"""
from gate92 import *
STEER=FIXED+['src/steer92.py']
class Release(Depth):
    low_at=None;trim=0.;val=0.
    def goal(self,phase,xy,yaw,theta,goal):
        moved=super().goal(phase,xy,yaw,theta,goal)
        d=self.c.get('release',{})
        if d and self.decision and phase=='open' and not self.latched:
            if self.low_at is None and 14.<theta<39. and self.contact_z<-d.get('start',1.0):
                self.low_at=self.tm
            if self.low_at is not None:
                self.val=ramp((self.tm-self.low_at)/1.0)*(1-ramp((theta-42)/11))
                self.trim=d.get('z',0.)*self.val
                self.opt['pinch']=3.-d.get('pinch',0.)*self.val
                self.opt['speed']=3.6-d.get('slow',0.)*self.val
                self.opt['sync']=1.35-d.get('sync',0.)*self.val
        return moved
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if self.trim and phase=='open':p=p+self.trim*.001*R[:,2]
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r['low_at']=self.low_at
        return r
def chosen(k,i,path=None,release=None,style='smooth'):
    return dict(setup_job(k,i,style,path=path),release=release or {})
if __name__=='__main__':
    with restrict():
        boot(Release)
        low={'unload':dict(pinch=3.),'reduce':dict(slow=1.6),'unbias':dict(sync=.45),
             'relieve':dict(z=.85),'shrink':dict(z=-.85),'hybrid':dict(pinch=2.,slow=1.5)}
        panel_high('overload',[chosen(k,111,release=o) for k,o in low.items()],['src/steer92.py'])
        jobs=[chosen(k,i,path=dict(length=-.10,first=.22,yaw=yaw,steer=True)) for k,yaw in
              [('longer',0.),('right',-1.45),('left',1.45)] for i in (92,93)]
        panel_high('steer',jobs,['src/steer92.py'])

