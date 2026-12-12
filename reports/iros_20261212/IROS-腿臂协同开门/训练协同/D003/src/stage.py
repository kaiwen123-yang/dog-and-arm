"""D003 same plant and physical budgets. Cache only mathematically identical sensor renders (no action replay)."""
from runner import *
from pathlib import Path
import fcntl,os,hashlib
import native2
W=Path(os.environ['W']);SRC=W/'src'
dec=read(SRC/'D003.json')
def lockcheck():
 assert rt.sha(SRC/'D003.json')==os.environ['DECSHA'] and dec['decision_id']==os.environ['DECID']
 assert rt.sha(V/'verified.json')==dec['evidence']['sha256'] and rt.sha(T/'verified.json')==read(V/'verified.json')['base']
 assert all(rt.sha(V/'src'/p)==h for p,h in read(V/'verified.json')['sources'].items())
 assert all(rt.sha(T/'src'/p)==h for p,h in dec['evidence']['depth_geometry_reference_sha256'].items())
 assert not os.environ['CUDA_VISIBLE_DEVICES'] and mj.__version__=='3.3.0' and rt.source()==read(V/'reg1/plan.json')['mm10']
def reserve(name):
 folder=W/name;folder.mkdir(exist_ok=True)
 with open(W/'roots.lock','a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  excluded=known()
  for key in ['geo1','geo2','sup2']:
   scenes=read(T/key/'plan.json')['scenes']
   excluded.extend(fingerprint(x) for x in (scenes.values() if isinstance(scenes,dict) else scenes))
  for prev in [*V.glob('*/scenes.json'),*W.glob('*/scenes.json')]:
   if prev.parent!=folder:excluded.extend(fingerprint(x) for x in read(prev).values())
  scenes=fresh('d003-'+name,dict(dev=8),excluded)
  seal(folder/'scenes.json',scenes);return scenes
def setup(name,scenes,jobs,files,protocol):
 lockcheck()
 frozen=read(V/'verified.json')['sources']
 assert all(j['scene'] in scenes and j['load'] in LEVELS for j in jobs.values())
 return dict(name=name,scenes=scenes,jobs=jobs,notes=protocol,source=rev,mm10=rt.source(),D002_sha=dec['evidence']['sha256'],phase=read(Q/'report.json')['best'],decision_sha=rt.sha(SRC/'D003.json'),decision_rev=dec['decision_id'],files={p:rt.sha(SRC/p) for p in ['stage.py','stage_env.sh','D003.json',*files]},frozen=frozen,friction=LEVELS,controller='Known closed geometry with calibrated wrist depth; RZ fixed reference station, 0.002s original verdict. No hardware.',cache='same scene, same exact physical qpos and qvel. Reuse RGBD only. No shared state, actions, labels, scores or time resets.')
def runset(plan,batches,workers):
 folder=W/plan['name'];seq=sum(batches,[])
 assert set(seq)==set(plan['jobs']) and len(seq)==len(set(seq))
 dispatch(folder,plan,run,batches,workers)
def cache(w,s,cutoff):
 # The camera scratch state must be advanced even on hits. Cache identity excludes no geometric inputs.
 sensor=w.writer.sensors;original=sensor.image
 folder=W/'renders'/fingerprint(s);folder.mkdir(parents=True,exist_ok=True)
 def image(q,v):
  if w.tick>cutoff:return original(q,v)
  addr=hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()
  path=folder/(str(w.tick)+'-'+addr+'.npz')
  with open(folder/'image.lock','a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if not path.exists():
    arr=original(q,v)
    temp=path.with_suffix('.pending')
    with open(temp,'wb') as f:np.savez(f,rgb=arr[0],z=arr[1],mask=arr[2])
    temp.replace(path)
    return arr
   d=sensor.scratch;d.qpos[:]=q;d.qvel[:]=v;mj.mj_forward(w.m,d)
   with np.load(path,allow_pickle=False) as a:return a['rgb'],a['z'],a['mask']
 sensor.image=image
def onboard(job,w,s):
 from importlib import import_module
 if job['controller']=='K':
  from regular import Regular
  return Regular(w,s,dict(pull=job['pull'],push=job['push']))
 return import_module(job['module']).build(w,s,{k:job[k] for k in ('mode','fault','pull','push','variant') if k in job})

@torch.no_grad()
def run(d,k,plan):
 job=plan['jobs'][k];s=plan['scenes'][job['scene']];w=n.World(rt.OLD9,s)
 ix=configuration(w,job['load']);ph=plan['phase'];phase(ph['dx'],ph['dy'])
 cache(w,s,1050 if plan['name']=='recovery' else 850)
 m=onboard(job,w,s);shadow=onboard(job,w,s)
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
    if plan['name']!='recovery' and not offcam and getattr(m,'camera_done',m.engage is not None):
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
