"""Recompute paired gains and how interventions affect loaded duration at fixed task and load.
Input: the original D004 jobs, original D002 K receipts and trace files. No physics.
"""
from pathlib import Path
import hashlib,json,collections,statistics
import numpy as np
R=Path('/root/autodl-tmp/iros-d004-20261212')
V=R.parent/'iros-track-20261212-01a26974'
A=('A','B','C','AB','AC','BC','ABC')
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(folder,ref):
 p=folder/'result.json';r=obj(p)
 h=sha(folder/'trace.npz')
 assert h==r['trace'] and r['root']==ref['root'] and r['task']==ref['task'] and r['job']['load']==ref['load']
 if folder.is_relative_to(R):
  rec=obj(R/'receipts'/(folder.name+'.json'))
  assert sha(p)==rec['result_sha'] and sha(folder/'issued.json')==rec['issued_sha']
  a=r['audit']
  assert a['K_trace']==ref['trace'] and a['verified'] and a['prefix_equal']
 else:assert h==ref['trace']
 with np.load(folder/'trace.npz',allow_pickle=False) as f:
  sig=f['signals'];k=sig[np.isin(sig[:,0],[4,5])]
  assert len(sig)==r['steps'] and len(k) and np.isfinite(k).all()
  outcome=['TCP'] if k[-1,2]>.005 else (['net_force'] if k[-1,1]>6 else [])
  assert bool(r['full'])==(r['events']==12)
  if not r['full']:assert outcome
  if folder.is_relative_to(R):assert outcome==r['audit']['violations']
  else:assert outcome==ref['violations']
  return dict(steps=r['steps'],trace=h,full=r['full'],events=r['events'],early=r['entry']['early'],violation=outcome,
      loaded_ms=len(k)*2,peak_N=float(k[:,1].max()),max_tcp_mm=float(k[:,2].max()*1000),last_angle_deg=float(k[-1,3]),terminal_tangent_mm=float(k[-1,8]*1000),
      both=bool(k[:,6].all()),supported=bool(k[:,17].all()),first_changed_ms=r.get('audit',{}).get('first_diff_ms'))
def main():
 base=obj(R/'src/panel.json')['K']
 assert len(base)==12 and len({b['root']for b in base})==4
 rows=[]
 for i,b in enumerate(base):
  q=get(V/b['origin']/b['key'],b)
  row=dict(index=i,task=b['task'],root=b['root'],load=b['load'],K=q)
  for arm in A:
   name=f'abc_{i:02}_{arm}'
   z=get(R/'jobs'/name,b)
   z.update(gained=bool(z['full'] and not q['full']),lost=bool(q['full'] and not z['full']),
            new_violation=bool(set(z['violation'])-set(q['violation']) or (z['early'] and not q['early'])),
            delta_loaded_ms=z['loaded_ms']-q['loaded_ms'],delta_peak_N=z['peak_N']-q['peak_N'])
   row[arm]=z
  rows.append(row)
 counts={}
 for a in A:
  v=[x[a]for x in rows]
  counts[a]={k:sum(int(r[k])for r in v) for k in ('full','early','gained','lost','new_violation')}
  counts[a]['E5']=sum(r['events']>=5 for r in v)
  counts[a]['changes']=sum(r['first_changed_ms'] is not None for r in v)
  counts[a]['eligible']=bool(counts[a]['gained'] and not counts[a]['lost'] and not counts[a]['new_violation'])
 gate=R/'jobs/abc_gate/result.json'
 voted=None
 if gate.exists() and (R/'receipts/abc_gate.json').exists():
  assert sha(gate)==obj(R/'receipts/abc_gate.json')['result_sha']
  g=obj(gate)
  for a in A:
   assert all(counts[a][k]==g['scores'][a][j] for k,j in [('gained','saved'),('lost','lost'),('new_violation','new_adverse'),('eligible','eligible')])
  eligible=sorted([a for a in A if counts[a]['eligible']],key=lambda a:(-counts[a]['gained'],len(a),A.index(a)))
  assert g['selected']==(eligible[0] if eligible else None)
  voted=g['decision']
 print(json.dumps(dict(conditions=12,roots=4,pairs=84,decision=voted,by_arm=counts,rows=rows),allow_nan=False))
if __name__=='__main__':main()
