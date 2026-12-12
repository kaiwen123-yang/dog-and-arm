"""Frozen, finite, simulation-only development run; no writes to the source repository or MM10 ledger."""
import os,sys,hashlib,json,subprocess as sp,fcntl,datetime,time,concurrent.futures as cf
from pathlib import Path
root=Path(__file__).resolve().parent
assert root.parent==Path('/root/autodl-tmp') and root.name.startswith('iros-door-align-')
m=json.loads((root/'plan.json').read_text())
assert m['base']=='377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'
assert not os.environ['CUDA_VISIBLE_DEVICES']
assert sp.check_output(['git','rev-parse','HEAD']).decode().strip()==m['base']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for f,v in m['files'].items():assert sha(root/f)==v
def stamp():return datetime.datetime.now().astimezone().isoformat()
def dump(p,data):
 tmp=p.with_suffix('.pending')
 with tmp.open('w') as fp:
  json.dump(data,fp,ensure_ascii=False,allow_nan=False,sort_keys=True);fp.flush();os.fsync(fp.fileno())
 tmp.replace(p)
def run(k):
 d=root/'results';p=d/(k.replace(':','-')+'.json')
 if p.exists():return json.loads(p.read_text())
 if p.with_suffix('.issued').exists():return {'job':k,'technical':'unresolved_issuance'}
 p.with_suffix('.issued').write_text(stamp())
 r=sp.run([sys.executable,'-B',str(root/'align_probe.py'),k],capture_output=True)
 try:
  assert r.returncode==0
  rec=json.loads(r.stdout);assert str(rec['i'])+':'+rec['variant']==k
  rec.update(job=k,at=stamp(),plan_sha=sha(root/'plan.json'))
 except Exception as e:
  rec={'job':k,'technical':type(e).__name__,'exit':r.returncode}
  (d/(p.stem+'.err')).write_bytes(r.stderr[-1500:])
 dump(p,rec)
 return rec
with (root/'writer.lock').open('a')as l:
 fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=root/'results';dest.mkdir(exist_ok=True)
 jobs=[str(i)+':'+v for i in m['draws']for v in m['variants']]
 jobs=[t for t in jobs if not t.endswith(':SVI') or int(t.split(':')[0])>=40]
 jobs.remove('1:RT')  # proof replay already complete with identical RT math
 assert len(set(jobs))==len(jobs)
 stats={'at':stamp(),'jobs':len(jobs),'done':0,'issues':0,'state':'running','substeps':0,'identity':sha(root/'plan.json')}
 dump(root/'status.json',stats)
 with cf.ThreadPoolExecutor(m['workers']) as pool:
  for f in cf.as_completed([pool.submit(run,j) for j in jobs]):
   row=f.result()
   if 'technical'in row:stats['issues']+=1
   else:stats['done']+=1;stats['substeps']+=row['steps']
   stats.update(last=row['job'],at=stamp())
   dump(root/'status.json',stats)
 stats.update(state='settled' if not stats['issues'] else 'inspect')
 dump(root/'status.json',stats)



