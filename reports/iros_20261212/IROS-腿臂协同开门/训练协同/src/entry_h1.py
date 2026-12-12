"""Paired diagnostic, H1 may veto first/repeated reach. Servo still owns grip, action and withdrawal."""
from native2 import *
from collections import deque
from types import MethodType
from scripts.mm10 import bridge
from scripts.mm09.vision import clean_input
from copy import deepcopy
EST='vis-geometric-1901-40960'
class Advisory:
 def __init__(self,baseline,folder=D):
  self.baseline=baseline;self.xs=deque(maxlen=6);self.pred=deque(maxlen=5);self.mods=[];self.calls=[]
  self.fresh=False;self.tick=-1;self.frame=-1; self.vetoes=0
  for seed in SEEDS:
   f=folder/f'{seed}.pt';assert rt.sha(f)==read(folder/f'{seed}.progress.json')['sha']
   z=torch.load(f,map_location='cpu',weights_only=True);m=head();m.load_state_dict(z['model']);self.mods.append((m.eval(),z))
 @torch.inference_mode()
 def observe(self,encoder,o):
  self.tick+=1;self.fresh=o['image'] is not None
  assert self.fresh==(self.tick%5==0) and 0<=o['time']-o['image_t']<.15
  if self.fresh:
   assert abs(o['image_t']-o['time'])<1e-7
   self.frame=self.tick;self.xs.append(public(encoder,o['p'],o['image']))
   h=torch.from_numpy(np.stack([self.xs[max(0,len(self.xs)-1+int(k))] for k in OFF]))[None]
   self.est=np.stack([decode(m,h,z)[0].numpy() for m,z in self.mods])
   assert np.isfinite(self.est).all();self.pred.append(self.est.mean(0))
 def assess(self):
  p=np.median(np.stack(self.pred),axis=0)
  return bool(self.fresh and len(self.pred)==5 and np.linalg.norm(p[:2])<.010 and abs(p[2])<np.deg2rad(1.))
 def install(self,nav):
  advisor=self
  class Gate(bridge.Gate):
   def step(self,p,e,goal,speed):
    prior=self.stage;super().step(p,e,goal,speed)
    if not prior and self.stage:
     ok=advisor.assess();advisor.calls.append([advisor.tick,ok])
     if not advisor.baseline and not ok:
      advisor.vetoes+=1;self.stage=0;self.since=0;self.frames=0
  self.cls=Gate;nav.route=Gate()
 def command(self,nav,o):
  a=clean_input(o);self.observe(nav.obs.nav.model,a)
  cmd,e,ok=nav.control(a)
  if not isinstance(nav.route,self.cls):
   # Feedback re-creates a base gate when revoking. Preserve its current counters.
   old=nav.route;nav.route=self.cls();nav.route.__dict__.update(vars(old))
  return np.clip(cmd,-n.SCALE,n.SCALE),e,ok
def run(d,k,plan):
 parent,arm=k.split('_');s=plan['scenes'][parent]
 w=n.World(rt.OLD9,s);n.enable(w,.003)
 j=dict(group='servo',oracle=False,estimator=EST)
 nav=vn.Feedback(w,j);a=Advisory(arm=='prior');a.install(nav)
 shadow=vn.Feedback(w,j);b=Advisory(arm=='prior');b.install(shadow)
 cost=Counter();rows=[];images=[];signals=[];entry=[];revokes=[];oldobs=w.j.observe;armed=False
 def meter(*args,**kw):
  phase=w.j.i;v=oldobs(*args,**kw);z=w.j.last
  signals.append([phase,z['net_door_n'],z['tcp_handle_m'],z['hinge_deg'],z['station_error_m'],z['heading_error_deg'],z['both'],z['jaw_m']]);return v
 w.j.observe=meter
 try:
  o=w.observe()
  while not o['done']:
   assert w.tick<9702
   cmd,e,ok=a.command(nav,o)
   changed=dict(o,oracle=np.full(25,np.nan),expert=np.full(9,np.nan),phase=-37,teacher_phase='deleted',object=None,success=None,failure=None)
   alt,ee,good=b.command(shadow,changed)
   assert np.array_equal(cmd,alt) and np.array_equal(e,ee) and ok==good and np.array_equal(a.est,b.est)
   if a.fresh:
    cover=vn.coverage(w.m,w.writer.sensors.scratch,s['side'],w.j.handle,*o['image'][1:])
    dx=np.linalg.norm(target(o)[3:]-vn.fk(s['side']).pose(o['p'][16:22])[0])
    images.append(np.r_[w.tick,cover['verified_sample_count'],int(cover['center_visible']),dx,target(o),a.est.ravel()])
   if nav.obs.armed and not armed:
    v=target(o);entry.append(dict(tick=w.tick,phase=w.j.i,early=w.j.i<2,outside=bool(np.linalg.norm(v[:2])>.02 or abs(v[2])>np.deg2rad(2)),truth=v.tolist(),h1=a.est.mean(0).tolist()))
   if armed and not nav.obs.armed:revokes.append(w.tick)
   armed=nav.obs.armed
   rows.append(np.r_[w.tick,w.j.i,armed,ok,o['time']-o['image_t'],e[:7],target(o),cmd])
   if w.tick%100==0:put(d/'progress.json',dict(at=now(),pid=os.getpid(),steps=w.j.steps,decisions=w.tick,frames=len(images),entries=len(entry),vetoes=a.vetoes))
   o=n.record_step(w,o,cmd,'student',cost)
  sig=np.array(signals);assert len(sig)==w.j.steps==cost['steps'] and len(w.j.events)==w.j.i
  trace(d,signals=sig,control=rows,exposure=images,applied=w.writer.arrays['high9_applied'],qpos=w.writer.arrays['qpos'],qvel=w.writer.arrays['qvel'])
  return dict(root=fingerprint(s),arm=arm,task=s['side']+str(s['goal']),steps=w.j.steps,decisions=w.tick,frames=len(images),events=w.j.i,full=bool(w.j.passed),failure=(w.j.failure or {}).get('reason'),first_failure=w.j.failure,event_log=w.j.events,peak=float(sig[:,1].max()),entry=entry,revokes=revokes,vetoes=a.vetoes,candidates=a.calls,hidden_invariance=w.tick,oracle=False,controller='frozen servo with H1 reach screen only' if not a.baseline else 'prior servo')
 finally:shadow.close();nav.close();w.close()
if __name__=='__main__':
 roots=[fingerprint(z) for folder in ['native1','native2'] for z in read(T/folder/'plan.json')['scenes'].values()]
 scenes=fresh('entryH1',dict(dev=4),roots)
 p=dict(scenes=scenes,code=rt.sha(__file__),servo=rt.sha(rt.locked(EST,'deploy.pt')),heads=[rt.sha(D/f'{s}.pt') for s in SEEDS],kind='4 roots x paired old servo and H1 reach veto only. No new grip authority',input='OSMesa, native RGBD, 0 latency, simulated, 10Hz camera; H1 uses rounded fp16 depth, three seed mean, last five new exposures median, requires xy<10mm and abs yaw<1deg at original permit')
 dispatch(T/'entry1',p,run,[[k+'_'+v for k in scenes for v in ('prior','veto')]],4)
