"""Use grasp-normal traction when the bar has turned. Remains engineering control with known hinge."""
from renew92 import *
NORMAL=NEXT+['src/normal92.py']
class Project(Renew):
    max_bias=0.;yshift=0.
    def goal(self,phase,xy,yaw,theta,goal):
        moved=super().goal(phase,xy,yaw,theta,goal)
        o=self.opt
        gain=ramp((theta-o.get('from',30.))/o.get('span',8.))*(1-ramp((theta-53.)/7.))
        goal=o.get('press',0.)*gain if phase=='open' else 0.
        self.yshift+=np.clip(goal-self.yshift,-.003,.003)
        self.max_bias=max(self.max_bias,abs(self.yshift))
        return moved
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if self.yshift:p=p-.001*self.yshift*R[:,1]
        return p,R
    def wheels(self,drive,d,state,target,yaw):
        self.leg_turn=drive.leg_yaw_gain
        return super().wheels(drive,d,state,target,yaw)
    def legs_extra(self):
        pos=super().legs_extra()
        if self.path.get('steer') and hasattr(self,'leg_turn'):pos+=self.leg_turn*self.turn
        return pos
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r['normal_mm']=self.max_bias
        return r
A=dict(interp=5,renew=2.7,recover=4.,relax=5.)
B=dict(interp=5,renew=2.8,recover=4.,relax=3.,pinch=4.,speed=4.2,sync=1.7,cap=18.)
C=dict(interp=5,renew=2.45,recover=3.5,relax=3.5,half=.35,extra=.9)
def screen(n,options):
    return test(n,[task(k,i,o,o.get('motion')) for k,o in options.items() for i in (92,93)],NORMAL[len(SOURCES):])
if __name__=='__main__':
    with restrict():
        boot(Project)
        screen('normal',{'normal1':dict(A,press=1.5),'normal2':dict(A,press=2.8),'normal3':dict(A,extra=1.25),
            'normal4':dict(B,press=2.),'normal5':dict(C,press=1.6),'normal6':dict(C,press=2.4)})

