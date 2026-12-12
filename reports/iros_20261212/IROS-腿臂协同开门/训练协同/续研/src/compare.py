"""Independent, no-integration audit. Trigger, transition, geometry, scoring and paired prefix checks."""
import numpy as np,os,json,hashlib
from pathlib import Path
from collections import Counter
from learning.multimodal.judge import PHASES
import recovery_pairs,recovery_audit
V=Path(os.environ['V']);T=Path(os.environ['T'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def pack(p,obj):
 x=p.with_suffix('.partial')
 with open(x,'w') as f:json.dump(obj,f,sort_keys=True,allow_nan=False,default=lambda z:z.tolist());f.flush();os.fsync(f.fileno())
 x.replace(p)
def same(a,b):return np.array_equal(a,b)
def raw(d):
 with np.load(d/'trace.npz',allow_pickle=False) as f:return {k:f[k] for k in f.files}
def checked(d,j,plan_hash):
 r=read(d/'result.json');assert r['trace']==sha(d/'trace.npz') and r['job']==j and r['key']==d.name
 assert r['plan']==plan_hash==read(d/'issued.json')['plan'] and not r['oracle']
 a=raw(d);f=a['signals'];u=a['applied'];c=a['control'];obs=a['sensor']
 assert all(np.isfinite(v).all() for k,v in a.items() if k!='image_sha')
 assert len(f)==r['steps'] and len(u)==r['decisions']==len(c)==len(obs)==r['hidden_invariance']
 assert len(a['qpos'])==len(a['qvel'])==len(u)+1 and (len(u)-1)*10<len(f)<=len(u)*10
 assert same(c[:,0],np.arange(len(c))) and same(c[:,1],f[::10,0]) and same(c[:,-9:].astype(u.dtype),u)
 assert same(obs[1:,68:75],u[:-1,2:]) and same(obs[:,-2],(np.arange(len(c))*.02).astype(obs.dtype))
 assert len(a['image_sha'])==r['frames'] and same(a['exposure'][:,0],5*np.arange(r['frames']))
 assert same(np.arange(12)[:r['events']],np.arange(len(r['event_log'])))
 prev=0
 for i,ev in enumerate(r['event_log']):
  end=ev['end_step'];assert ev['phase']==PHASES[i] and end>prev and abs(ev['time_s']-end*.002)<1e-6
  assert (f[prev:end,0]==i).all();prev=end
 assert (f[prev:,0]==r['events']).all() and r['full']==(r['events']==12 and r['failure'] is None)
 assert abs(f[:,1].max()-r['peak'])<1e-7 and np.allclose(np.linalg.norm(f[:,8:11],axis=1),f[:,2],rtol=1e-6,atol=1e-8)
 assert np.allclose(np.linalg.norm(f[:,14:17],axis=1),f[:,1],rtol=1e-6,atol=1e-8)
 load=f[(f[:,0]==4)|(f[:,0]==5)]
 if r['full']:assert load[:,1].max()<=6 and load[:,2].max()<=.005 and f[:,0].max()==11
 z=f[-1]; flags=[]
 if not r['full']:
  assert r['first_failure']['step']==len(f) and abs(r['first_failure']['net_door_n']-z[1])<1e-7 and abs(r['first_failure']['tcp_handle_m']-z[2])<1e-7
  if r['failure']=='grip_base_handle_or_load_limit':
   if z[1]>6:flags.append('net_force')
   if z[2]>.005:flags.append('TCP')
   if z[4]>.020 or z[5]>2:flags.append('zone')
   assert flags
  else:flags.append(r['failure'])
 event={k:r[k] for k in ['key','task','root','steps','decisions','events','full','failure','peak','entry','ikfail','trace','sw','job','frames']}
 event.update(cause=flags,first_failure=r['first_failure'],phases=[v['end_step'] for v in r['event_log']],detail=r.get('detail',{}))
 if len(load):
  event.update(max_tcp_mm=float(1000*load[:,2].max()),peak_N=float(load[:,1].max()),max_angle=float(load[:,3].max()),n_load=len(load),unsupported=int((load[:,17]==0).sum()),not_both=int((load[:,6]==0).sum()),terminal_tangent_radius_z_mm=(1000*load[-1,8:11]).tolist(),p95_abs_mm=np.quantile(abs(load[:,8:11])*1000,.95,axis=0).tolist())
 return event
def contrast(ref,cur,r):
 a,b=raw(ref),raw(cur);s=read(ref/'result.json')
 assert s['root']==r['root'] and s['job']['load']==r['job']['load'] and s['task']==r['task']
 assert s['entry']==r['entry'] and same(a['image_sha'],b['image_sha']) and same(a['exposure'],b['exposure'])
 n=min(len(a['applied']),len(b['applied']));diff=np.where((a['applied'][:n]!=b['applied'][:n]).any(axis=1))[0]
 t=int(diff[0]) if len(diff) else n
 for k,bound in [('qpos',t+1),('qvel',t+1),('applied',t),('sensor',min(n,t+1)),('signals',t*10)]:
  assert same(a[k][:bound],b[k][:bound]),(k,cur,t)
 return dict(key=r['key'],ref=ref.name,task=r['task'],load=r['job']['load'],first_diff=t if len(diff) else None,ref_E=s['events'],E=r['events'],rescued=bool(r['full'] and not s['full']),degraded=bool(not r['full'] and s['full']),failure=r['failure'])
def group(rr):
 return dict(n=len(rr),steps=sum(q['steps'] for q in rr),decisions=sum(q['decisions'] for q in rr),**{'E'+str(i):sum(q['events']>=i for q in rr) for i in (2,3,4,5,6,7,12)},causes=dict(Counter(x for q in rr for x in q['cause'])),peak_N=max((r['peak'] for r in rr),default=None),over6_all=sum(r['peak']>6 for r in rr))
def inspect(d):
 plan=read(d/'plan.json');digest=sha(d/'plan.json');state=read(d/'state.json')
 assert digest==state['plan'] and state['state']=='complete'
 assert plan['decision_sha']==sha(V/'instructions'/plan['decision_sha']) and plan['decision_rev']==read(V/'instructions'/plan['decision_sha'])['decision_id']
 assert all(sha(V/'src'/f)==v for f,v in plan['files'].items())
 assert all(sha(T/'src'/f)==v for f,v in plan.get('dependencies',{}).items())
 assert len(plan['jobs'])==len(list(d.glob('*/issued.json')))==len(list(d.glob('*/result.json')))
 rows=[];pairs=[]
 for key,job in plan['jobs'].items():
  r=checked(d/key,job,digest);rows.append(r)
  if 'reference_run' in plan:
   ref=V/plan['reference_run'];assert sha(ref/'plan.json')==plan['reference']
   pairs.append(contrast(ref/(job['scene']+'_'+job['load']+'_G'),d/key,r))
 summary=group(rows);assert all(summary[f]==state[f] for f in ('steps','decisions')) and summary['E12']==state['full'] and summary['n']==state['done']
 result=dict(plan=digest,decision=plan['decision_rev'],pid=state['pid'],summary=summary,rows=rows,pairs=pairs,by_load={l:group([r for r in rows if r['job']['load']==l]) for l in ('lo','mid','hi')})
 if 'mode' in rows[0]['job']:
  rec=recovery_pairs.mixed(d) if 'hold_ref' in plan else recovery_audit.audit(d)
  result['recover']=rec
  for item in rec['details'].values():
   if item['retry'] is not None:
    assert item['accepted'] is not None and item['recovery_contact_substeps']==0 and item['recovery_unsupported_substeps']==0
 return result
if __name__=='__main__':
 import sys
 folder=V/'audits';folder.mkdir(exist_ok=True)
 for name in sys.argv[1:]:
  r=inspect(V/name);pack(folder/(name+'.json'),r);print(name,r['summary'],sum(p['rescued'] for p in r['pairs']),sum(p['degraded'] for p in r['pairs']))
