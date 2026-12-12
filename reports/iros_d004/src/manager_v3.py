"""Single writer, persistent attempts, explicit re-admission only after inspection."""
import os,sys,time,json,hashlib,fcntl,subprocess,datetime,shutil,traceback
from pathlib import Path
S=Path(__file__).resolve().parent
R=S.parent
J=R/'jobs'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,r):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:
  json.dump(r,f,ensure_ascii=False,sort_keys=True,allow_nan=False); f.flush();os.fsync(f.fileno())
 t.replace(p)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def event(action,**info):
 row=dict(at=now(),action=action,**info)
 with (R/'logs'/(now()[:10]+'.jsonl')).open('a') as f:
  print(json.dumps(row,ensure_ascii=False),file=f,flush=True);os.fsync(f.fileno())
 print(json.dumps(row,ensure_ascii=False),flush=True)
def alive(pid,k):
 try:return k.encode() in Path('/proc/%s/cmdline'%pid).read_bytes().split(b'\0')
 except OSError:return False
def resources():
 c=Path('/sys/fs/cgroup')
 usage=int((c/'cpu.stat').read_text().split()[1])
 anon=int((c/'memory.stat').read_text().split()[1])/2**30
 return dict(cpu_cores_quota=25,cpu_usec=usage,anon_GiB=round(anon,2),memory_limit_GiB=120,free_disk_GiB=round(shutil.disk_usage(R).free/2**30,1))
def record(k):
 d=J/k;p=d/'result.json';r=read(p)
 if (d/'trace.npz').exists():assert r['trace']==sha(d/'trace.npz')
 assert r.get('key',k)==k and r['physics_steps']>=0 and r['training_updates']>=0
 rcp=R/'receipts'/(k+'.json')
 if rcp.exists():assert read(rcp)['result_sha']==sha(p)
 else:
  stamp=dict(at=now(),job=k,result_sha=sha(p),issued_sha=sha(d/'issued.json'),**{a:r.get(a) for a in ['physics_steps','training_updates','full','failure','root','trace','events','selected']})
  put(rcp,stamp);event('sealed',**{a:v for a,v in stamp.items() if a!='at'})
 return r
def main():
 lock=(R/'writer.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
 assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['DECID']=='IROS-D004'
 decision=os.environ['DECSHA']
 assert len(read(J/'preflight/result.json')['K'])==12
 done={};active={};bad={};procs={};issued=set()
 for p in sorted(J.glob('*/issued.json'),key=lambda p:p.stat().st_mtime):
  k=p.parent.name;issued.add(k);info=read(p);pid=info.get('pid',0)
  if pid and alive(pid,k):active[k]=pid
  elif (p.parent/'result.json').exists():done[k]=record(k)
  else:bad[k]='inspect unresolved issue'
 event('start',decision=decision,pid=os.getpid(),restored=len(done),adopted=active)
 prior=resources();t0=time.monotonic();gpu={};last_gpu=-1000
 while True:
  for k,pid in list(active.items()):
   proc=procs.get(k)
   if (proc.poll() is None if proc else alive(pid,k)):continue
   del active[k]
   try:done[k]=record(k)
   except Exception as e:
    bad[k]=str(e);event('inspect',key=k,pid=pid,reason=repr(e))
  res=resources()
  dt=time.monotonic()-t0
  busy=round((res['cpu_usec']-prior['cpu_usec'])/1e6/max(dt,.0001),2)
  prior=res.copy();t0=time.monotonic()
  if time.monotonic()-last_gpu>=25:
   last_gpu=time.monotonic()
   try:
    u,m,cap=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],timeout=4).decode().split(','))
    gpu=dict(sample_at=now(),util_pct=u,used_MiB=m,total_MiB=cap)
   except Exception:gpu={}
  res.update(cpu_used=busy,gpu=gpu,worker_gpu=False)
  width=2 if len(done)<2 else 3 if len(done)<5 else 6
  if len(done)>=24 and len(bad)==0:width=11
  if len(done)>=100 and not bad and busy<19.5:width=12
  if busy>21 or res['anon_GiB']>102 or res['free_disk_GiB']<35:width=0
  ok=sha(S/'decision.json')==decision and not (R/'HOLD').exists()
  ns={};exec((S/'queue_v3.py').read_text(),ns)
  pending=list(dict.fromkeys(x for x in ns['ready'](done,issued) if x not in issued))
  for k in pending:
   if not ok or len(active)>=width:break
   family=k.split('-')[0].split('_')[0];worker=S/(family+'_run.py')
   if k.startswith('abc_fresh_'):worker=S/'abc_fresh_run.py'
   if not worker.exists() or not (R/(family+'.ready')).exists():continue
   if family=='domain' and not k.endswith('-nominal') and not (R/'variants.ready').exists():continue
   if k in ('abc_gate','abc_report') and not (S/'abc_gate_run.py').exists():continue
   if k.startswith('force-') and not '-train-' in k and not (S/'force_eval.py').exists():continue
   if sum(x.startswith(family) for x in bad)>=2:continue
   if family=='force' and sum(x.startswith(family) for x in active)>=3:continue
   if family=='verify' and sum(x.startswith(family) for x in active)>=1:continue
   if sha(S/'decision.json')!=decision or (R/'HOLD').exists():break
   protected=read(R/'frozen-v3.json')
   assert all(sha(S/f)==h for f,h in protected.items()),'frozen sources changed'
   d=J/k;d.mkdir()
   cmd=[sys.executable,'-B',str(worker),k,str(d)]
   info=dict(job=k,at=now(),command=cmd,decision=decision,source={p.name:sha(p) for p in [*S.glob(family+'*.py'),S/'queue_plan.py',S/'manager_v3.py',S/'queue_v2.py',S/'queue_v3.py',S/'env.sh']})
   put(d/'issued.json',info);issued.add(k)
   with (d/'stdout.log').open('ab') as f:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
   info['pid']=proc.pid;put(d/'issued.json',info)
   active[k]=proc.pid;procs[k]=proc;event('issued',key=k,pid=proc.pid,workers=width)
  prog={}
  for k,pid in active.items():
   path=J/k/'progress.json'
   prog[k]=dict(pid=pid,progress=read(path) if path.exists() else {})
  def total(v):return sum(r[v] for r in done.values())
  def inflight(v):return sum(a['progress'].get(v,0) for a in prog.values())
  state=dict(at=now(),root=str(R),tmux='dog-arm-iros-d004',manager_pid=os.getpid(),decision_sha=decision,dispatch=ok,worker_limit=width,resources=res,active=prog,inspect=bad,complete=list(done),pending=pending,physics_steps=total('physics_steps'),training_updates=total('training_updates'),running_steps=inflight('physics_steps'),running_updates=inflight('training_updates'))
  put(R/'status.json',state)
  if not active and ((R/'STOP_AFTER_DRAIN').exists() or (ok and not pending)):
   state['terminal']='inspect' if bad else 'drained';put(R/'status.json',state);event(state['terminal'],n=len(done));break
  time.sleep(2)
if __name__=='__main__':main()
