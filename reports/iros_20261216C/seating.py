"""Post hoc contact reserve study. Move the grasp centre on approach; never change the scoring site."""
from lanes import *
from reseat import slew,ramp
from scipy.spatial.transform import Rotation
class Seated(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.style=c['style']
        self.z0=c['reserve_mm'];self.pre=self.z0
        self.loan=self.twist=self.jtrim=self.lateral=self.pace=0.
        self.start_gap=None;self.maxangle=0.;self.rows=[]
    def goal(self,phase,xy,yaw,theta,goal):
        if phase=='open' and self.old_z is not None:self._late_depth()
        moved=super().goal(phase,xy,yaw,theta,goal)
        if phase=='open' and self.old_z is not None:
            t=self.tm;a=self.angle;z=self.contact_z
            align,boost,side,width,direct=self.style
            closing=ramp((a-28.)/18.)
            start=ramp((t-.30)/1.7)
            window=start*(1.-closing)
            force=self.load_gate
            # Preserve some inward reserve until the grasp has turned enough to push on the side of the rod.
            self.pre=slew(self.pre,self.z0*(1.-ramp(t/1.1))+.72*ramp((-z-1.3)/1.1),3.8)
            self.twist=slew(self.twist,window*align,10.)
            self.pace+=.005*(self._speed_now-self.pace)
            self.maxangle=max(self.maxangle,a)
            risk=max(ramp((z-2.72)/1.54),ramp((self.err-3.96)/.83))
            go=ramp((1.95-self.pace)/1.5)*(1.-self.brake_gate)
            self.loan=slew(self.loan,start*(boost*go*(1.-risk)-4.8*risk)*(1.-ramp((a-49)/9.)),6.5)
            self.jtrim=slew(self.jtrim,window*width,4.5)
            self.lateral=slew(self.lateral,side*start*(1.-ramp((a-40.)/15.)),3.)
            if self.start_gap is None:self.start_gap=[self.contact_z,self.err]
            if (self.k-self.start)%50==0:self.rows.append([self.tm,a,self.pace,z,self.err,self.pre,self.twist,self.loan,self.lateral,self.jtrim])
        elif phase not in ('pregrasp','approach_arm','grasp','open'):
            self.pre=slew(self.pre,0.,5.);self.loan=slew(self.loan,0.,5.)
            self.jtrim=slew(self.jtrim,0.,6.)
        return moved
    def step(self,m,d):
        if self.phase=='open'and self.jtrim:
            d.ctrl[22]=np.clip(d.ctrl[22]-.0005*self.jtrim,.001,.025)
        super().step(m,d)
    def tweak(self,phase,p,R,a):
        base=p.copy();q,R=super().tweak(phase,p,R,a)
        if phase in ('pregrasp','approach_arm','grasp'):return q+.001*self.z0*R[:,2],R
        if phase not in ('open','hold'):return q,R
        if self.twist:R=Rotation.from_euler('z',self.twist,degrees=True).as_matrix()@R
        if self.style[-1]:
            arc=ramp((self.angle-28.)/15.)
            q=base+(q-base)*arc
        return q+.001*(self.pre*R[:,2]+self.loan*np.r_[self._robot_t,0.]+self.lateral*R[:,1]),R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['seating']=dict(before=self.start_gap,peak_deg=self.maxangle,trace100=np.round(self.rows,5).tolist())
        return r
# yaw, tangential progress, signed lateral compensation, jaw command, direct arm.
STYLES=[[0.,0.,0.,0.,0],[0.,1.4,1.65,1.5,1],[-16.,.55,1.25,1.8,1],[16.,.55,1.25,1.8,1],
    [-26.,.55,.25,1.,1],[0.,.35,2.85,.5,0]]
def design():
    def jobs(i,p):
        c=getold('pull60',i,p)['case']
        return [dict(c,group='seat'+str(j),style=a,reserve_mm=3.25,hand='depth')for j,a in enumerate(STYLES)]
    return dict(seatA=jobs(908,'sustain')+jobs(906,'sustain')+jobs(908,'release'),
                seatB=sum([jobs(i,'sustain')for i in [903,901,904,902,905,907]],[]))
def check(r):
    c=r['case'];q=getold('pull60',r['env'],r['profile'])
    assert r['initial']==q['initial'] and c['env']==q['case']['env']
    assert r['pass_strict']==(r['pass_p6']and r['arm_min_rad']>=0)
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
if __name__=='__main__':lane('seat',Seated,design(),['seating'],4,check)
