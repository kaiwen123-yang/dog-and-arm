"""Independent development receipts. Same D001 rendering, controls, plant, and unmodified native judge."""
from geo_rz import *
from collections import Counter
V=Path(os.environ['V'])
LEVELS=dict(lo=.1,mid=1.6,hi=3.2)
def make_scenes(name,count=4):
 excluded=known()
 for key in ('geo1','geo2','sup2'):
  ss=read(T/key/'plan.json')['scenes'];excluded.extend(fingerprint(s) for s in (ss.values() if isinstance(ss,dict) else ss))
 for p in V.glob('*/scenes.json'):
  if p.parent.name!=name:excluded.extend(fingerprint(s) for s in read(p).values())
 dest=V/name;dest.mkdir(exist_ok=True)
 scenes=fresh('track-'+name,dict(dev=count),excluded)
 seal(dest/'scenes.json',scenes);return scenes
def controller(job,w,s):
 if job['controller']=='G':return RZ(w,s)
 from importlib import import_module
 return import_module(job['module']).build(w,s,job)
def plan_for(name,scenes,jobs,files,notes):
 assert rt.sha(T/'verified.json')=='74406574db2c682a5fa60f63ef3101d5c2279b2b142fbe8ee47848ba706d8e18'
 v=read(T/'verified.json')
 for p in ['geo_rz.py','phase_fit.py','depth_pose.py','contact_probe.py','seed_probe.py','native2.py','learn.py','handoff_supervisor.py']:
  assert v['files'][p]==rt.sha(T/'src'/p),p
 assert all(r['scene'] in scenes and r['load'] in LEVELS for r in jobs.values())
 return dict(name=name,jobs=jobs,scenes=scenes,notes=notes,source=rev,mm10=rt.source(),base=rt.sha(T/'geo1/plan.json'),old=rt.sha(T/'verified.json'),phase=read(Q/'report.json')['best'],decision_sha=os.environ['DECSHA'],decision_rev=os.environ['DECID'],files={p:rt.sha(V/'src'/p) for p in ['runner.py','env.sh',*files]},protocol='Fixed original station. Closed known geometry; no hardware. 500Hz native E1 to E12; 50Hz actions, 10Hz wrist, 5mm, 6N, original exits. Hinge frictionloss in N m. No live oracle input. Conditions in names, not features.',friction=LEVELS)
def issue(name,plan,batches,width):
 assert len(set(sum(batches,[])))==len(sum(batches,[]))==len(plan['jobs']) and set(sum(batches,[]))==set(plan['jobs'])
 assert (V/'instructions'/plan['decision_sha']).is_file() and rt.sha(V/'instructions'/plan['decision_sha'])==plan['decision_sha']
 # Reuse the frozen single-writer dispatcher. Its decision field points to the base D001, decision_rev/decision_sha govern this job.
 dispatch(V/name,plan,run,batches,width)
def configuration(w,level):
 n.enable(w,.003);j=w.j;i=j.hinge.dofadr.item()
 assert not w.tick and not j.steps and len(n.PHASES)==12 and w.m.opt.timestep==.002
 assert w.cfg['grasp_error_m']==.005 and w.cfg['grip_net_force_limit_n']==6 and w.cfg['travel_m']==.30
 assert w.m.dof_damping[i]==.3 and w.m.dof_frictionloss[i]==.1
 w.m.dof_frictionloss[i]=LEVELS[level]
 return i
@torch.no_grad()
def run(d,k,plan):
 job=plan['jobs'][k];s=plan['scenes'][job['scene']];w=n.World(rt.OLD9,s)
 ix=configuration(w,job['load']);ph=plan['phase'];phase(ph['dx'],ph['dy'])
 m=controller(job,w,s);shadow=controller(job,w,s)
 j=w.j;st=j.station.copy();pk=j.parking.copy()
 rows=[];frames=[];signals=[];cost=Counter();entry=None;old=j.observe;aux=[];sensor=[];history=[]
 def meter(data,q,v,*args,**kw):
  stage=j.i;res=old(data,q,v,*args,**kw);z=j.last
  er=data.site_xpos[j.tcp]-data.site_xpos[j.handle]
  h=data.site_xpos[j.handle]-data.xanchor[j.hinge.id];r=np.hypot(h[0],h[1])
  rad=(er[0]*h[0]+er[1]*h[1])/r;tan=(-er[0]*h[1]+er[1]*h[0])/r
  signals.append([stage,z['net_door_n'],z['tcp_handle_m'],z['hinge_deg'],z['station_error_m'],z['heading_error_deg'],z['both'],z['jaw_m'],tan,rad,er[2],*z['finger_n'],v[ix],*res.door_force,float(res.supported.all()),res.force_norm_sum,*data.actuator_force[m.mp.actuator_ids[16:23]]])
  return res
 j.observe=meter;start=time.monotonic();offcam=False
 try:
  o=w.observe()
  with arm_interp(w,m.interp):
   while not o['done']:
    assert w.tick<9702
    a=clean_input(o);cursor=m.nav.obs.cursor;ph0=int(m.nav.phases[cursor])
    cmd,e,ok=m.act(a)
    alt,ee,yes=shadow.act(clean_input(dict(o,phase=-1,oracle=None,expert=None,object=None,teacher_phase='masked',failure='masked')))
    assert np.array_equal(alt,cmd) and np.array_equal(ee,e) and ok==yes and np.isfinite(cmd).all()
    assert np.all(abs(cmd)<=n.SCALE+1e-7)
    if hasattr(m,'diag'):aux.append(m.diag())
    if a['image'] is not None:
     vis=vn.coverage(w.m,w.writer.sensors.scratch,s['side'],j.handle,*a['image'][1:])
     frames.append([w.tick,m.est.fresh,vis['verified_sample_count'],vis['center_visible'],float(a['image'][2].mean())])
     history.append(hashlib.sha256(b''.join(p.tobytes() for p in a['image'])).hexdigest())
    if w.tick==m.engage:
     entry=dict(tick=w.tick,phase=j.i,early=j.i<2,estimate=e[:7].tolist(),truth=target(o).tolist())
    if not offcam and getattr(m,'camera_done',m.engage is not None):
     n.clock_only(w);offcam=True
    rows.append(np.r_[w.tick,j.i,cursor,ph0,ok,m.est.fresh,m.hold,m.engage is not None,e[:7],target(o),cmd])
    sensor.append(np.r_[a['p'],a['prev'],a['executor'],a['time'],a['image_t']])
    if w.tick%200==0:put(d/'progress.json',dict(pid=os.getpid(),at=now(),steps=j.steps,decisions=w.tick,frames=len(frames),armed=m.engage))
    o=n.record_step(w,o,cmd,'student',cost)
  sig=np.array(signals);assert j.steps==len(sig)==cost['steps'] and j.i==len(j.events) and w.tick==len(rows)
  assert np.isfinite(sig).all() and np.isfinite(rows).all() and np.isfinite(sensor).all() and np.isfinite(aux).all()
  assert np.array_equal(j.station,st) and np.array_equal(j.parking,pk) and w.m.dof_frictionloss[ix]==LEVELS[job['load']]
  a=w.writer.arrays;u=np.asarray(a['high9_applied'])
  assert np.array_equal(np.asarray(rows)[:,-9:].astype('f'),u.astype('f'))
  trace(d,control=rows,signals=sig,exposure=frames,applied=u,qpos=a['qpos'],qvel=a['qvel'],sensor=sensor,aux=aux,image_sha=np.array(history,dtype='S64'))
  load=sig[(sig[:,0]==4)|(sig[:,0]==5)]
  result=dict(root=fingerprint(s),task=s['side']+str(s['goal']),job=job,steps=j.steps,decisions=w.tick,frames=len(frames),events=j.i,full=bool(j.passed),failure=(j.failure or {}).get('reason'),first_failure=j.failure,event_log=j.events,peak=float(sig[:,1].max()),entry=entry,hold=bool(m.hold),ikfail=m.fail,sw=m.sw,hidden_invariance=w.tick,oracle=False,wall_s=time.monotonic()-start)
  if len(load):
   result.update(max_tcp_mm=float(load[:,2].max()*1000),loaded_peak=float(load[:,1].max()),loaded_n=len(load),both_fraction=float(load[:,6].mean()),last_error_mm=(load[-1,8:11]*1000).tolist(),max_angle=float(load[:,3].max()))
  if hasattr(m,'report'):result['detail']=m.report()
  return result
 finally:m.nav.close();shadow.nav.close();w.close()
if __name__=='__main__':
 name='load_ref';scenes=make_scenes(name)
 jobs={k+'_'+l+'_G':dict(controller='G',scene=k,load=l) for l in ('hi','mid','lo') for k in scenes}
 issue(name,plan_for(name,scenes,jobs,[],'RZ with depth; no new model, actuator, or station. Fresh balanced development roots.'),[list(jobs)],8)
