"""Static validation of D005 native, versioned paired control experiments. No queue writes or physics."""
from causal_joint import *
from pathlib import Path
from collections import Counter,defaultdict
import sys
R0=F/'jobs'
def summary(rows):
 return dict(n=len(rows),roots=len(set(r['root'] for r in rows)),K=sum(r['K']for r in rows),closed=sum(r['e12']for r in rows),
      clean_K=sum(r['K']and r['K_delay']>=0 for r in rows),clean_closed=sum(r['e12']and r['earliness_ms']<=0 for r in rows),
      gained=sum(r['e12']and not r['K'] for r in rows),lost=sum(r['K']and not r['e12']for r in rows),
      early=sum(r['earliness_ms']>0 for r in rows),new_early=sum(r['earliness_ms']>0 and r['K_delay']>=0 for r in rows),
      eligible=sum(r['band_N'] is not None for r in rows),triggered=sum(r['activated']for r in rows),
      tcp_fail=sum('TCP'in r['cause']for r in rows),force_fail=sum('net_force'in r['cause']for r in rows))
def inspect(name,i,old=True):
 row,x=merge(name,'forward')
 assert row['from_zero'] and row['origin']==0
 assert row['cfg']==get(R0/'frozen05'/'forward'/'result.json')['cfg']
 if old:
  h=get(R/'src/panel.json')['K'][i];d=V/h['origin']/h['key']
  k=get(d/'result.json');a=trace(d,h['trace'])
  assert row['K_trace']==h['trace'] and k['root']==row['root'] and row['K_full']==k['full']
  assert get(R0/name/'native_plan.json')['friction']=={'lo':.1,'mid':1.6,'hi':3.2}[k['job']['load']]
 else:
  k,a=merge(name,'K')
  assert k['root']==row['root'] and k['from_zero']
  assert k['task']==row['task'] and k['load']==row['load']
 n=min(len(x['applied']),len(a['applied']))
 cmd=first((x['applied'][:n]!=a['applied'][:n]).any(1))
 leg=first((x['low'][:n,2:14]!=0).any(1))
 t=min([j for j in [cmd,leg,n]if j is not None])
 same=cmd is None and leg is None
 if same:assert k['steps']==row['steps']
 assert np.array_equal(a['qpos'][:t+1],x['qpos'][:t+1])
 assert np.array_equal(a['qvel'][:t+1],x['qvel'][:t+1])
 assert np.array_equal(a['sensor'][:t+1],x['sensor'][:t+1])
 assert np.array_equal(a['signals'][:t*10],x['signals'][:t*10])
 assert np.array_equal(a['image_sha'],x['image_sha'])
 sign=row['task'].startswith('pull')
 c=x['aux'];cfg=row['cfg']
 where=np.flatnonzero((c[:,0]==cfg['when']) & (c[:,-1]!=0))
 val=None;level=None
 if sign and len(where):
  h=int(where[0])
  val=float(np.median(c[h-6:h,4]))
  # Check the vector projection against public signals and previous station estimate.
  from geo_rz import estimate_base
  from effort_proxy import tcp_jacobian
  force_preds=[]
  for w in range(h-6,h):
   p=x['sensor'][w,:52];e=x['control'][w-1,8:15]
   rot,base=estimate_base(p,np.array([.6,.30]),np.pi/4,e)
   handle=base+rot@tcp_jacobian(p[16:22])[0];v=handle[:2]-[1.50,-.425]
   tang=np.r_[-v[1],v[0],0.]/np.linalg.norm(v)
   force_preds.append(float(-(rot@c[w,1:4])@tang))
  assert np.max(abs(np.array(force_preds)-c[h-6:h,4]))<1e-5
  assert abs(val-row['detail']['band_measurement'])<1e-6
  level=cfg['band'][0]<=val<=cfg['band'][1]
  assert level==(row['detail']['band_trigger']==cfg['when']) and level==(not same)
 else:assert same
 result=check_summary(row,x)
 result.update(key=name,idx=i,task=row['task'],load=row['load'],K=k['full'],K_delay=k['entry']['tick']*20-k['event_log'][1]['end_step']*2,
  K_events=k['events'],K_trace=k['trace'],K_steps=k['steps'],K_failure=k['failure'],prefix=t,band_N=val,activated=not same,first_body=leg,first_command=cmd,
  actual_support_missing=int((x['signals'][100:,17]==0).sum()),arm_margin_rad=row['arm_margin'],leg_margin_rad=row['leg_margin'])
 if sign and row['sw'] is not None and np.any(c[:,1:4]):result['force_recomputed']=force(x,row)
 if not old:
  result['delta_to_K']=compare(x,a)
 elif i in (5,8):
  result['ablation']={}
  for tag in ('arm','no_force','no_leg','no_wheel','clock','analytic'):
   other,b=merge(f'ab{i:02}_{tag}',tag)
   assert other['root']==row['root'] and other['K_trace']==k['trace']
   result['ablation'][tag]=dict(stats=check_summary(other,b),delta=compare(x,b))
 return result
def main():
 old=[inspect(f'frozen{i:02}',i)for i in range(12)]
 out=dict(old=summary(old),pairs=old)
 if '--fresh' in sys.argv:
  fresh=[inspect(f'new{i:02}_{l}',i,False)for i in range(8)for l in ('lo','mid','hi')]
  assert not set(r['root']for r in old)&set(r['root']for r in fresh)
  assert len({r['root']for r in fresh})==8
  out.update(fresh=summary(fresh),new_pairs=fresh)
  for key in ('task','load'):
   out['by_'+key]={v:summary([r for r in fresh if r[key]==v])for v in sorted({r[key] for r in fresh})}
 print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
