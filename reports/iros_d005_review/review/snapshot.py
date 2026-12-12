"""D005 single-ledger read-back. Snapshot and seal cross-check only. No writes on D54."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,sys,os
F=Path(os.environ['F'])
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
s=read(F/'status.json');dec=sha(F/'src/decision.json')
assert dec==s['decision_sha']=='1baab7030c61033a4bb8bfe284db956e38d28f39fc9ac6cc62fd804ef8801f8f'
assert len(s['complete'])==len(set(s['complete']))
plans={};entries=[];modes=Counter();selection=Counter();budget=Counter();hashes=set();replays={};insight={}
for w,h in s['waves'].items():
 p=F/'plans'/w;assert sha(p)==h
 plans[w]=read(p)
for k in s['complete']:
 d=F/'jobs'/k;meta=read(F/'receipts'/(k+'.json'));r=read(d/'result.json');spec=read(d/'spec.json');issued=read(d/'issued.json')
 assert meta['issued_sha']==sha(d/'issued.json') and meta['result_sha']==sha(d/'result.json')
 assert issued['decision_sha']==dec and issued['spec_sha']==sha(d/'spec.json')
 w=issued['wave'];assert issued['wave_sha']==s['waves'][w] and spec==plans[w]['tasks'][k]
 assert meta['physics_steps']==r['physics_steps']and meta['training_updates']==r['training_updates']
 mode=r.get('mode');budget[w]+=r['physics_steps'];modes[w]+=1
 if mode in ('full','fork') and 'rows' in r:
  assert r['physics_steps']==sum(x['physics_steps'] for x in r['rows'])+r['shared_steps']
  assert len(spec['candidates'])==len(r['rows'])
  for x in r['rows']:
   p=d/x['id'];assert read(p/'result.json')==x
   if '--traces'in sys.argv:assert x['trace']==sha(p/'trace.npz')
   assert x['from_zero']==(mode=='full') and x['origin']+x['physics_steps']==x['steps']
   assert x['full']==(x['events']==12 and not x['failure']) and x['hidden_invariance']==x['decisions']
   if x['full']:assert x['loaded_peak']<=6 and x['max_tcp_mm']<=5 and x['station_peak_mm']<=20 and x['heading_peak_deg']<=2
   selection[mode]+=1;hashes.add(x['trace'])
   row={t:x.get(t) for t in ['id','from_zero','task','root','load','K_trace','K_full','origin','trace','events','early','full','truncated','violations','max_angle','terminal_angle','max_tcp_mm','loaded_peak','station_peak_mm','loaded_slip','ikfail','steps','physics_steps']}
   entries.append(dict(job=k,wave=w,receipt=meta['result_sha'],**row))
 elif r.get('render_only') and r.get('part') is None:
  assert sha(d/r['file'])==r['sha256']
  replays[k]=dict(bytes=r['bytes'],hash=r['sha256'],frames=r['frames'],source=r['metadata'].get('pair'))
 elif k in ('body_gate','body2_gate','sense-audit'):insight[k]=r
 elif r['physics_steps']:selection['qualification']+=1
assert sum(budget.values())==s['physics_steps']
out={k:s.get(k) for k in ('at','terminal','decision_sha','training_updates','physics_steps','pid','tmux','pending','waiting','inspect')}
out.update(jobs=len(s['complete']),active=sorted(s['active']),mode_counts=selection,distinct_traces=len(hashes),rendered=replays,jobs_per_wave=modes,steps_per_wave=budget,plans=s['waves'],checks=insight,observations=entries)
print(json.dumps(out,allow_nan=False))
