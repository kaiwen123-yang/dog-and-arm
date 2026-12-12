"""Development-only D001 depth-to-RZ. Nominal fixture constants, offline templates, proprio and synchronous wrist depth.
No learned actuator. H1 and H2 are shadow heads only. Never uses a live world joint for an IK initialization.
"""
from native2 import *
from seed_probe import arm_interp,IK,Rotation,body
from phase_fit import phase,dp,Q
from scripts.mm09.vision import clean_input
from refit import model,A
from scripts.mm10.learning10 import rz
def known():
 out=[]
 for name in ('entry1','native1','native2','sup1'):
  ss=read(T/name/'plan.json')['scenes'];out.extend([fingerprint(x) for x in (ss.values() if isinstance(ss,dict) else ss)])
 mech=read(T/'mech/plan.json')['native']['draws']
 for s in (mech.values() if isinstance(mech,dict) else mech):
  if 'perturbation' in s:out.append(fingerprint(s))
 return out
class Relative:
 def __init__(self,side,coef):
  self.depth=dp.DepthPose(side);self.coef=coef;self.estimate=None;self.last=None;self.k=-1;self.frames=0;self.valid=0
  self.vold=None;self.wold=None
 def __call__(self,o,engaged):
  p=o['p'];self.k+=1;self.fresh=False
  assert abs(o['time']-.02*self.k)<1e-6 and np.isfinite(p).all()
  vel=float(p[35:39]@self.coef);rate=float(p[-3:]@-p[-6:-3])
  if self.estimate is not None:
   h=-.010*(rate+self.wold);x=.010*(vel+self.vold)
   e=self.estimate;e[0]-=x;e[4]-=x;rot=rz(h)[:2,:2]
   for lo in [0,4]:e[lo:lo+2]=rot@e[lo:lo+2]
   ang=np.arctan2(e[2],e[3])+h;e[2:4]=[np.sin(ang),np.cos(ang)]
  self.vold=vel;self.wold=rate
  if not engaged and o['image'] is not None:
   assert self.k==5*self.frames and abs(o['time']-o['image_t'])<1e-6
   self.frames+=1
   mea=self.depth.estimate(p,*o['image'][1:])
   if mea is not None:
    self.fresh=True;self.valid+=1;self.last=self.k;self.estimate=np.r_[mea[:2],np.sin(mea[2]),np.cos(mea[2]),mea[3:],0.]
  valid=self.last is not None and (engaged or self.k-self.last<7.5)
  return (self.estimate.copy() if self.estimate is not None else np.zeros(8)),bool(valid)
def estimate_base(p,station,yaw,e):
 up=-p[46:49].astype(float);up/=np.linalg.norm(up)
 rot=rz(yaw-np.arctan2(e[2],e[3]))@dp._level(up)
 ht=np.mean(dp._wheel_height(p[:12],up))-.0014
 xy=station-np.linalg.solve(rot.T[:2,:2],e[:2])
 return rot,np.r_[xy,ht]
class RZ:
 def __init__(self,w,s):
  self.nav=nav=vn.Feedback(w,dict(oracle=False,group='strict'))
  self.est=Relative(s['side'],nav.obs.nav.coefs);self.clock=0
  self.station=np.array(w.cfg['base_xyz_m'][:2]);self.yaw=float(w.cfg['base_yaw_rad'])
  self.mp=w.writer.mapping;self.off=self.mp.offset[16:22];self.scale=self.mp.scale[16:22]
  self.ik=IK(w.m);self.data=mj.MjData(w.m);self.ik.d.qpos[:]=w.m.key('home').qpos
  self.ref=np.load(vn.sensors.OLD/f'B/full/{np.argmax(nav.tag):04}/episode/qpos.npy',allow_pickle=False)
  self.engage=None;self.offset=np.zeros(6);self.last=None;self.hold=False;self.interp=[False];self.fail=0
  self.fade=int(np.flatnonzero(nav.phases>=8)[0]);self.sw=None
 def act(self,a):
  nav=self.nav;k=self.clock;self.clock+=1;cursor=nav.obs.cursor;ph=int(nav.phases[cursor])
  nav.group='servo' if ph>=10 else 'strict'
  if nav.obs.armed and ph>=4 and self.sw is None:self.interp[0]=True;self.sw=k
  e,valid=self.est(a,self.engage is not None)
  nav.fresh=self.est.fresh
  if self.engage is None and not valid:
   # Orient wrist using approach posture only. A missing view never authorizes motion toward the door.
   nav.route=vn.bridge.Gate();nav.obs.cursor=min(cursor+1,nav.obs.switch-1)
   cmd=nav.ref[nav.obs.cursor].copy();cmd[:2]=0.
  elif self.hold or (nav.obs.armed and ph<=3 and (not valid or np.linalg.norm(e[:2])>.014 or abs(np.arctan2(e[2],e[3]))>np.deg2rad(1.5))):
   self.hold=True;cmd=np.r_[0.,0.,a['prev'][16:]]
  else:
   nav.estimate=lambda unused:(e,valid)
   cmd=nav.control(a)[0].copy()
  if nav.obs.armed and ph<2:cursor=nav.obs.switch;ph=int(nav.phases[cursor])
  qcmd=self.off+self.scale*cmd[2:8]
  if not self.hold and nav.obs.armed and 2<=ph<=9:
   if self.engage is None:
    assert self.est.fresh and nav.route.frames>=11
    self.engage=k
   b2,x2=estimate_base(a['p'],self.station,self.yaw,e)
   self.data.qpos[:]=self.ref[cursor];self.data.qpos[self.ik.q]=qcmd;mj.mj_kinematics(self.ik.m,self.data)
   goal=self.data.site_xpos[self.ik.site].copy();ori=self.data.site_xmat[self.ik.site].reshape(3,3).copy()
   alpha=min(1.,(k-self.engage+1)/40)
   if ph>=8:alpha=max(0.,1.-(cursor-self.fade+1)/80)
   if alpha>0:
    self.ik.d.qpos[:3]=x2;self.ik.d.qpos[3:7]=np.roll(Rotation.from_matrix(b2).as_quat(),1)
    q,pe,ae=self.ik.solve(goal,ori,qcmd,iterations=10)
    if pe<.002 and ae<.03:self.offset=q-qcmd
    else:self.fail+=1
    nxt=qcmd+np.clip(alpha*self.offset,-.08,.08)
    if self.last is not None:nxt=self.last+np.clip(nxt-self.last,-.028,.028)
    cmd[2:8]=(nxt-self.off)/self.scale
  cmd=np.clip(cmd,-n.SCALE,n.SCALE);self.last=self.off+self.scale*cmd[2:8]
  return cmd,e,valid
@torch.no_grad()
def run(d,k,plan):
 s=plan['scenes'][k];w=n.World(rt.OLD9,s);n.enable(w,.003)
 ph=plan['phase'];phase(ph['dx'],ph['dy'])
 m=RZ(w,s);shadow=RZ(w,s);heads=[model(f,r) for f in (D,A) for r in SEEDS]
 rows=[];frames=[];xs=[];signals=[];cost=Counter();entry=None;old=w.j.observe
 def meter(*args,**kw):
  stage=w.j.i;res=old(*args,**kw);v=w.j.last
  signals.append([stage,v['net_door_n'],v['tcp_handle_m'],v['hinge_deg'],v['station_error_m'],v['heading_error_deg'],v['both'],v['jaw_m']]);return res
 w.j.observe=meter
 try:
  o=w.observe()
  with arm_interp(w,m.interp):
   while not o['done']:
    assert w.tick<9702
    a=clean_input(o);cmd,e,ok=m.act(a)
    alt,ee,yes=shadow.act(clean_input(dict(o,phase=-1,oracle=None,expert=None,object=None,teacher_phase=None,failure='masked')))
    assert np.array_equal(alt,cmd) and np.array_equal(ee,e) and ok==yes
    h=np.r_[e[:2],np.arctan2(e[2],e[3]),e[4:7]];y=target(o)
    if a['image'] is not None:
     xs.append(public(m.nav.obs.nav.model,a['p'],a['image']))
     buf=torch.from_numpy(np.stack([xs[max(0,len(xs)-1+int(j))] for j in OFF]))[None]
     out=np.array([decode(net,buf,z).numpy()[0] for net,z in heads])
     vis=vn.coverage(w.m,w.writer.sensors.scratch,s['side'],w.j.handle,*a['image'][1:])
     frames.append(np.r_[w.tick,m.est.fresh,vis['verified_sample_count'],y,h,out.ravel()])
    if w.tick==m.engage:
     entry=dict(tick=w.tick,phase=w.j.i,early=w.j.i<2,outside=bool(np.linalg.norm(y[:2])>.02 or abs(y[2])>np.deg2rad(2)),truth=y.tolist(),prediction=h.tolist())
     # After the verified approach the closed-door geometry is no longer refreshed.
     n.clock_only(w)
    rows.append(np.r_[w.tick,w.j.i,ok,m.est.fresh,m.hold,m.engage is not None,h,y,cmd])
    if w.tick%150==0:put(d/'progress.json',dict(pid=os.getpid(),at=now(),steps=w.j.steps,decisions=w.tick,frames=len(frames),valid=m.est.valid,armed=m.engage))
    o=n.record_step(w,o,cmd,'student',cost)
  sig=np.array(signals);assert w.j.steps==len(sig)==cost['steps'] and w.j.i==len(w.j.events)
  trace(d,control=rows,signals=sig,exposure=frames,applied=w.writer.arrays['high9_applied'],qpos=w.writer.arrays['qpos'],qvel=w.writer.arrays['qvel'])
  return dict(root=fingerprint(s),task=s['side']+str(s['goal']),steps=w.j.steps,decisions=w.tick,frames=len(frames),valid=m.est.valid,events=w.j.i,full=bool(w.j.passed),failure=(w.j.failure or {}).get('reason'),first_failure=w.j.failure,event_log=w.j.events,peak=float(sig[:,1].max()),entry=entry,locked=m.hold,ikfail=m.fail,sw=m.sw,hidden_invariance=w.tick,oracle=False,controller='calibrated closed-door geometry, proprioceptive dead reckoning after permit + RZ, template closure. no learned control')
 finally:m.nav.close();shadow.nav.close();w.close()
if __name__=='__main__':
 rep=read(Q/'report.json');assert rep['eligible'] and rt.sha(dp.__file__)==read(Q/'plan.json')['pose']
 assert read(A/'reload.json')['exact']==3
 scenes=fresh('geo1',dict(dev=4),known())
 p=dict(scenes=scenes,phase=rep['best'],code=rt.sha(__file__),calibration=rt.sha(Q/'report.json'),e0=rt.sha(c.E0),kind='depth + encoder RZ diagnostic; no oracle. H1 H2 shadow only',imager='native 128 wrist depth, 10Hz no noise, 0 latency until permit, calibrated intrinsics, known closed door, then odometry only',seeds=list(SEEDS),models=[rt.sha(f/f'{s}.pt') for f in (D,A) for s in SEEDS])
 dispatch(T/'geo1',p,run,[list(scenes)],4)
