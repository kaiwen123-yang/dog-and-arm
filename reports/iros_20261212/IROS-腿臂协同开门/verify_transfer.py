"""Read D54 traces on the server and export only compact verification receipts. Use --partial before completion.
The independent audit verifies trace integrity, primary paired prefixes, and the logged events, not every hidden solver state."""
from pathlib import Path
import subprocess as sp,os,hashlib,json,sys,base64,zlib
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plans={}
for name in ['transfer','seed']:
 p=D/(name+'_plan.json');plan=read(p)
 for file,h in plan['files'].items():assert sha(D/file)==h
 plans[name]=plan|dict(hash=sha(p))
script=r"""
import hashlib,base64,zlib,json
from pathlib import Path
import numpy as np
d=Path('/root/autodl-tmp')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
out={};original=None
# Acquisition and scoring are distinct; never call an action generator in this audit.
for label,plan in plans.items():
 folder=d/plan['study']
 assert sha(folder/'plan.json')==plan['hash']
 for f,h in plan['files'].items():assert sha(folder/f)==h
 status=read(folder/'status.json');assert status['identity']==plan['hash']
 scenes=read(folder/'scenes.json')
 if original is None:original=scenes
 assert scenes==original and len(scenes)==len({json.dumps(x['perturbation'],sort_keys=True)for x in scenes})==128
 assert partial or (status['state']=='settled' and not status['issues'])
 found=[];ids=set()
 for receipt in sorted((folder/'results').glob('*.json')):
  r=read(receipt)
  if 'technical' in r:raise RuntimeError(str(r))
  i=r['i'];t=r['variant'];j=scenes[i]
  assert i in plan['draws'] and t in plan['variants'] and (i,t) not in ids and r['plan_sha']==plan['hash']
  ids.add((i,t))
  assert j['id']==r['scene'] and r['task']==j['side']+str(j['goal']) and r['parent']==hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()
  assert r['full']==(r['events']==12) and len(r['events_log'])==r['events'] and bool(r['failure'])!=r['full']
  r['receipt_sha']=sha(receipt)
  if not partial:
   f=folder/'traces'/(receipt.stem+'.npz')
   assert sha(f)==r['trace_sha256']
   with np.load(f,allow_pickle=False)as data:
    wave,q,v,a,c=[data[x]for x in ('signals','qpos','qvel','applied','correction')]
   n=r['steps'];k=r['decisions'];assert len(wave)==n and len(q)==len(v)==k+1 and len(a)==k and (k-1)*10<n<=k*10
   assert all(np.isfinite(ar).all()for ar in (wave,q,v,a,c))
   assert hashlib.sha256(q[0].tobytes()).hexdigest()==r['init_sha'] and abs(r['peak']-float(wave[:,0].max()))<.00002
   names="approach_base settle reach_handle grasp open hold release retreat_arm post_release_hold stow retreat_base final".split()
   ph=wave[:,4].astype(int);assert np.all(np.diff(ph)>=0)
   for z,event in enumerate(r['events_log']):
    m=event['end_step'];assert ph[m-1]==z and event['phase']==names[z] and (m==n or ph[m]==z+1)
    assert abs(event['time_s']-m*.002)<1e-8
    assert abs(wave[m-1,0]-event['net_door_n'])<.00002
   if r['failure']:assert r['first_failure']['step']==n and ph[-1]==r['events']
   k0=r['engage'] if r['engage'] is not None else k
   hh=hashlib.sha256()
   for ar in [q[:k0+1],v[:k0+1],a[:k0],wave[:k0*10,:4]]:hh.update(ar.tobytes())
   w=(ph==4)|(ph==5);active=(wave[:,6]>0)
   taskdone=wave[-1,3]
   r['audit']=dict(prefix32=hh.hexdigest(),trace_bytes=f.stat().st_size,end_angle=float(taskdone),both_ms=int(active.sum()*2),
     full_within6=bool(r['full'] and r['peak']<=6),max_open_tcp_mm=float(1000*wave[w,1].max()) if w.any() else None,
     active_impulse_Ns=float(.002*wave[w,0].sum(dtype=np.float64)) if w.any() else None,
     pre_e4_over6_ms=int(2*np.sum((ph<4)&(wave[:,0]>6.))),
     post_e4_over6_ms=int(2*np.sum((ph>=4)&(wave[:,0]>6.))),
     e4_ms=round(r['events_log'][3]['time_s']*1000) if r['events']>=4 else None,
     trigger_lag_ms=int(r['switch_tick']*20-r['events_log'][3]['end_step']*2) if r['events']>=4 and r['switch_tick'] is not None else None)
  found.append(r)
 if not partial: assert ids=={(i,t)for i in plan['draws'] for t in plan['variants']}
 out[label]=dict(rows=found,status=status)
out['scenes']=original
# Only compare geometric initial conditions of registered historical development splits. Never load sealed outcomes.
if not partial:
 def key(s):return json.dumps([s['side'],s['goal'],s['perturbation']],sort_keys=True)
 checked={}
 for name in ('engineering','train','diagnostic','dev'):
  old=read(d/'mm09-20261210'/'splits'/(name+'.json'))
  checked[name]=len({key(x) for x in old}&{key(x) for x in original})
 out['exact_draw_overlap']=checked
 byid={}
 for data in [out['transfer'],out['seed']]:
  for r in data['rows']:
   h=(r['scene'],r['init_sha'],r['prefix'],r['audit']['prefix32'],r['engage'],r['reference_sha'],r['ref_actions'])
   assert byid.setdefault(r['i'],h)==h
 out['prefixes_confirmed']=len(byid)
print(base64.b64encode(zlib.compress(json.dumps(out,allow_nan=False).encode())).decode())
"""
partial='--partial'in sys.argv
cmd='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ionice -c3 nice -n18 /root/miniconda3/bin/python -B -'
payload=('partial='+repr(partial)+'\nplans='+repr(plans)+'\n'+script).encode()
use=sp.check_output(['ssh','-T','-o','BatchMode=yes','d54',cmd],input=payload)
r=json.loads(zlib.decompress(base64.b64decode(use)))
for k in plans:
 print(k,r[k]['status'])
 for v in plans[k]['variants']:
  b=[row for row in r[k]['rows'] if row['variant']==v]
  print(v,len(b),sum(i['full']for i in b),sum(i['peak']>6 for i in b))
if not partial:
 print('matched',r['prefixes_confirmed'],'draw overlap',r['exact_draw_overlap'])
 (D/'paired_receipts.json').write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')

