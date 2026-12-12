"""D006 single writer. Each immutable wave is committed before its first action."""
import json,os,datetime,time,hashlib,fcntl,subprocess as sp,sys,shutil,re,traceback
from pathlib import Path
F=Path(os.environ['G']);S=F/'src';J=F/'jobs';L=F/'logs';P=F/'plans';C=F/'receipts'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def put(p,v):
 t=p.with_suffix('.tmp'+str(os.getpid()))
 with t.open('w') as f:json.dump(v,f,allow_nan=False,sort_keys=True);f.flush();os.fsync(f.fileno())
 t.replace(p)
def log(action,**v):
 r=dict(at=now(),action=action,**v)
 with (L/(now()[:10]+'.jsonl')).open('a') as f:
  print(json.dumps(r),file=f,flush=True);os.fsync(f.fileno())
 print(r,flush=True)
def cpu():
 c=Path('/sys/fs/cgroup')
 return int((c/'cpu.stat').read_text().split()[1]),round(int((c/'memory.stat').read_text().split()[1])/2**30,2)
def islive(pid,k):
 try:return k.encode() in Path('/proc/%d/cmdline'%pid).read_bytes().split(b'\0')
 except OSError:return False
def seal(k):
 d=J/k;p=d/'result.json';r=read(p);cp=C/(k+'.json')
 for a in ['physics_steps','training_updates']:assert r[a]>=0
 if cp.exists():
  meta=read(cp);assert sha(p)==meta['result_sha'] and sha(d/'issued.json')==meta['issued_sha']
 else:
  meta=dict(job=k,at=now(),issued_sha=sha(d/'issued.json'),result_sha=sha(p),physics_steps=r['physics_steps'],training_updates=r['training_updates'])
  put(cp,meta);log('sealed',job=k,sha=meta['result_sha'],steps=r['physics_steps'],updates=r['training_updates'])
 return r
def main():
 fp=(F/'dispatch.lock').open('a');fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock=os.environ['DECSHA'];dec=read(S/'decision.json')
 assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES'] and dec['revision']==7 and dec['active'] and dec['allowed_simulation_only'] and not dec['real_hardware']
 assert sha(S/'decision.json')==lock
 active={};procs={};done={};bad={};issued=set();waves={};specs={};source={};gpu={};last=-100
 for p in sorted(J.glob('*/issued.json'),key=lambda p:p.stat().st_mtime):
  k=p.parent.name;issued.add(k);pid=read(p).get('pid',0)
  if pid and islive(pid,k):active[k]=pid
  elif (p.parent/'result.json').exists():done[k]=seal(k)
  else:bad[k]='incomplete, requires inspection'
 log('start',pid=os.getpid(),decision=lock,restored=len(done))
 prev=cpu()[0];t=time.monotonic()
 while True:
  for k,pid in list(active.items()):
   if (procs[k].poll() is None if k in procs else islive(pid,k)):continue
   del active[k]
   try:done[k]=seal(k)
   except Exception as e:bad[k]=str(e);log('inspect',job=k,reason=repr(e))
  for p in sorted(P.glob('*.json')):
   if p.name in waves:continue
   wave=read(p);assert wave['decision']==lock
   for k,s in wave['tasks'].items():
    assert re.fullmatch('[A-Za-z0-9_-]+',k) and k not in specs,k
    specs[k]=s;source[k]=(p,sha(p),wave['sources'])
   waves[p.name]=sha(p);log('register',wave=p.name,n=len(wave['tasks']),sha=waves[p.name])
  z,mem=cpu();dt=max(.0001,time.monotonic()-t);used=round((z-prev)/dt/1e6,2);prev=z;t=time.monotonic()
  if t-last>40:
   last=t
   try:gpu=dict(zip(['percent','used_MiB','total_MiB'],map(int,sp.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],timeout=4).decode().split(','))))
   except Exception:gpu={}
  free=round(shutil.disk_usage(F).free/2**30,1);cap=12 if used<19 else 11
  if used>21.5 or mem>100 or free<32:cap=0
  allow=sha(S/'decision.json')==lock and not (F/'HOLD').exists()
  waits={};pending=[]
  for k,s in sorted(specs.items(),key=lambda x:x[1].get('priority',10)):
   if k in issued:continue
   needs=s.get('needs',[])
   if any(a not in done for a in needs):waits[k]='dependencies';continue
   if any(not done[a].get(f,False) for a,f in s.get('require',{}).items()):waits[k]='qualification';continue
   p,h,src=source[k]
   if not allow or sum(specs[a].get('workers',1) for a in active)+s.get('workers',1)>cap:pending.append(k);continue
   if sha(p)!=h or any(not (S/f).exists() or sha(S/f)!=b for f,b in src.items()):waits[k]='integrity';continue
   worker=S/s['worker'];d=J/k
   if not worker.exists():waits[k]='worker';continue
   assert sha(S/'decision.json')==lock and worker.name in src
   d.mkdir();put(d/'spec.json',s)
   cmd=[sys.executable,'-B',str(worker),k,str(d)]
   info=dict(job=k,at=now(),command=cmd,sources=src,spec_sha=sha(d/'spec.json'),decision_sha=lock,wave=p.name,wave_sha=h)
   put(d/'issued.json',info);issued.add(k)
   with (d/'stdout.log').open('ab') as out:proc=sp.Popen(cmd,stdout=out,stderr=sp.STDOUT)
   info['pid']=proc.pid;put(d/'issued.json',info)
   active[k]=proc.pid;procs[k]=proc;log('issued',job=k,pid=proc.pid,wave=p.name)
  prog={}
  for k,pid in active.items():
   q=J/k/'progress.json';prog[k]=dict(pid=pid,progress=read(q) if q.exists() else {})
  state=dict(at=now(),tmux='dog-arm-iros-d006',pid=os.getpid(),root=str(F),decision_sha=lock,active=prog,complete=list(done),inspect=bad,waiting=waits,pending=pending,waves=waves,
     physics_steps=sum(r['physics_steps'] for r in done.values()),training_updates=sum(r['training_updates'] for r in done.values()),
     resources=dict(cpu=used,limit=25,cap=cap,anon_GiB=mem,free_GiB=free,gpu=gpu,cuda=False))
  close=(F/'FINAL').exists() and not(active or pending or bad or waits)
  if close:state['terminal']='drained'
  put(F/'status.json',state)
  if close:log('drained',n=len(done));break
  time.sleep(1.5)
if __name__=='__main__':main()
