"""Read-only audit of one ledger snapshot. Does not change status, dispatch, or import worker modules."""
from pathlib import Path
import hashlib,json,collections
R=Path('/root/autodl-tmp/iros-d004-20261212')
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 s=obj(R/'status.json')
 d=sha(R/'src/decision.json')
 assert s['decision_sha']==d=='6da7e265a2912cee4f7bd0b5d02ddb8d3faf6a106679afc7601a42ed17f68c3f'
 assert len(set(s['complete']))==len(s['complete'])
 keys=s['complete'];rows=[];tot=collections.Counter()
 for key in keys:
  folder=R/'jobs'/key
  rec=obj(R/'receipts'/(key+'.json'))
  assert sha(folder/'issued.json')==rec['issued_sha'] and sha(folder/'result.json')==rec['result_sha']
  assert obj(folder/'issued.json')['decision']==d
  v=obj(folder/'result.json')
  if (folder/'trace.npz').is_file():assert sha(folder/'trace.npz')==v['trace']
  for field in ['physics_steps','training_updates']:
   assert rec[field]==v[field] and v[field]>=0
   tot[field]+=rec[field]
  row={k:rec.get(k)for k in ('at','job','result_sha','issued_sha','physics_steps','training_updates','root','events','full','failure','trace','selected')}
  if key.startswith('abc_') and isinstance(v.get('audit'),dict):
   z=v['audit']
   row['pair']={k:z[k] for k in ('arm','task','load','K_full','K_violations','K_early','verified','prefix_equal','changed_applied','early','violations','loaded_peak_N','loaded_tcp_mm','first_diff_ms') if k in z}
  if key.startswith('domain-'):
   row.update(task=v['task'],split=v['split'],variant=v['variant'],friction=v['config']['frictionloss_Nm'],damping=v['config']['damping_Nms_rad'],measured=v.get('measured',{}),applied=v['config']['applied_factors'],early=(v.get('entry') or {}).get('early'))
   if v.get('entry') and len(v['event_log'])>=2:row['permit_minus_E2_ms']=20*v['entry']['tick']-2*v['event_log'][1]['end_step']
  rows.append(row)
 for k in ['physics_steps','training_updates']:assert s[k]==tot[k]
 summary={k:s.get(k) for k in ['at','physics_steps','training_updates','running_steps','running_updates','worker_limit','dispatch','decision_sha','tmux','manager_pid']}
 summary['active']=sorted(s['active']);summary['inspect']=list(s['inspect']);summary['complete_count']=len(keys)
 print(json.dumps(dict(summary=summary,rows=rows),allow_nan=False))
if __name__=='__main__':main()
