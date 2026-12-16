"""Late, bounded reallocation of shear and stance after rollback. Exploratory, independent plan.
All variants must duplicate the first part of the existing 908 trace until the measured event.
"""
from recover_arc import Restart,sample
from progress import solve
from lanes import *
from reseat import slew,ramp
from scipy.spatial.transform import Rotation
# Additional arc advance, optional rotation, lateral bias, enable the online base optimizer.
variants=[[1.35,0.,0.,False],[1.35,0.,0.,True],[2.75,0.,0.,True],
          [1.35,-14.,-2.3,True],[1.35,14.,1.9,True],[1.5,0.,-2.3,True],
          [1.7,0.,2.,True],[1.20,-9.,-.5,True]]
class Shear(Restart):
    def __init__(self,c):
        super().__init__(c)
        self.shear=None;self.settle_time=0.;self.advance_cmd=0.;self.yaw_degrees=0.;self.side_cmd=0.
        self.goal_terms=c['shear']
        self.old_angle=0.
    def goal(self,phase,xy,yaw,theta,goal):
        ret=super().goal(phase,xy,yaw,theta,goal)
        if phase!='open' or self.old_z is None:return ret
        if self.shear is None and self.detected_at is not None:
            # Recovered to a firm grip, but net progress remains small after a measurable retreat.
            recovering=(self.peaktravel-self.angle>2.5 and self.arc_vel>-.58 and self.err<4.15 and self.last_force<3.3)
            self.settle_time=max(0.,self.settle_time+(.002 if recovering else -.004))
            if self.settle_time>=.26:self.shear=[self.k-self.start,self.angle,self.contact_z,self.err]
        if self.shear is None:return ret
        amp,rotation,lateral,authority=self.goal_terms
        fade=ramp((self.k-self.start-self.shear[0])*.002/.85)*(1.-ramp((self.angle-36.)/14.))
        danger=max(ramp((self.err-3.83)/.99),ramp((self.last_force-3.50)/1.64))
        need=ramp((2.4-self.arc_vel)/1.15)*(1.-self.brake_gate)
        # Cancel opposing axial reference only up to the currently measured reserve.
        phaseweight=1.-ramp(self.depth/1.55)
        guide=phaseweight*(max(self._hx,0.)*max(self._conflict,0.)+amp)
        self.advance_cmd=slew(self.advance_cmd,fade*need*guide*(1.-danger),6.)
        self.side_cmd=slew(self.side_cmd,fade*lateral,2.)
        self.yaw_degrees=slew(self.yaw_degrees,fade*rotation,5.)
        return ret
    def observe(self,m,d,t,q,v,target,phase,c):
        before=len(self.logB);super().observe(m,d,t,q,v,target,phase,c)
        if len(self.logB)==before or not self.goal_terms[-1] or self.shear is None:return
        axis=d.xmat[self.body].reshape(3,3)[:,0].copy();axis[2]=0.;axis/=np.linalg.norm(axis)
        tcp=d.site_xpos[self.tcp]
        u,feat,diag=solve(q[23:29],self.ctrl.obs.j,self.limits,tcp-d.xpos[self.body],axis,np.r_[self._robot_t,0.],
             d.site_xmat[self.tcp].reshape(3,3)[:,2],self.x_cmd,self.v_cmd,math.radians(self.angle),self.target_angle,
             math.radians(self.arc_vel),self.err,self.contact_z,self.dz,self.last_force,self.brake_gate,'full',True,True)
        self.u[:]=u;self.logB[-1][6:15]=feat;self.logB[-1][15:19]=u.tolist()
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase=='open' and self.shear is not None:
            if self.yaw_degrees:R=Rotation.from_euler('z',self.yaw_degrees,degrees=True).as_matrix()@R
            p=p+.001*(self.advance_cmd*np.r_[self._robot_t,0.]+self.side_cmd*R[:,1])
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['recovery_trigger']=self.shear
        return r
def build(i,p,j):return dict(sample(i,p,0),group='shear'+str(j),shear=variants[j])
def check(r):
    src=P('receipts')/(r['id'].replace(r['group'],'reopen0')+'.json')
    if src.is_file():
        a=read(src);assert all(a[k]==r[k]for k in ['prefix','initial','opening'])
        if r['recovery_trigger'] is None:assert r['digest']==a['digest']
        else:
            stop=r['recovery_trigger'][0]
            with np.load('contacts/'+r['id']+'.npz')as z,np.load('contacts/'+a['id']+'.npz')as u:
                assert np.array_equal(z['sample'][:stop],u['sample'][:stop])
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
def run():
    integrity()
    files=FULL+['src/'+x+'.py'for x in ['lanes','align','recover','buffer','recover_arc','progress','shear']]
    with P('shear.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot(Shear)
        f.limit_raw=f.limit
        def allocate(prev,active):return cap(prev,active,4)
        def record(path,data):save('shear.status.json'if str(path)=='status.json'else path,data)
        def factory(*args,**kwargs):return ProcessPoolExecutor(max_workers=4)
        writeplan(P('delivery/shear.design.json'),dict(frozen=variants,selection='908 sustain only; if strict, select lowest peak, then shortest opening; then check remaining 7 + 6 paired regressions'))
        with patch.object(f,'limit',allocate),patch.object(f,'save',record),patch.object(f,'ProcessPoolExecutor',factory):
            group=wave('shearA',[build(908,'sustain',j) for j in range(len(variants))],files,check)
            rows=list(group.values())
            win=sorted((q['peak_N'],q['open_steps'],int(q['group'][5:])) for q in rows if q['pass_strict'] and not q['off_fingers'])
            phases=['shearA']
            if win:
                j=win[0][-1]
                jobs=[build(i,'sustain',j)for i in range(901,908)]+[build(i,t,j)for i in [906,908]for t in ['quiet','release','reverse']]
                rows+=list(wave('shearB',jobs,files,check).values());phases.append('shearB')
            save('delivery/shear.done.json',dict(compare(rows),phases=phases,winners=win,at=now()))
if __name__=='__main__':run()
