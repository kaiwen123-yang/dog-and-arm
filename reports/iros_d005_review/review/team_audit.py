"""D005 independent paired validation. No integration, robot or actuator calls. Requires the original D002/004/005 trees.
Run under D005 env.sh. --fresh reads second transfer pairs. --cuts requires the complete paired ablations.
"""
from causal_joint import *
from collections import Counter
from functools import lru_cache
import sys
controls=('analytic','clock','arm','no_leg','no_wheel')
def smooth(v):
 z=min(1,max(0.,v))
 return z**3*(10-15*z+6*z*z)
def config():
 plan=get(F/'plans/19team.json')
 row=plan['tasks']['team00']['candidates'][0].copy()
 assert row.pop('id')=='team'
 assert row['push']=='K'
 return row
def old(i):
 k=get(R/'src/panel.json')['K'][i];p=V/k['origin']/k['key']
 r=get(p/'result.json');x=trace(p,k['trace'])
 return r,x
def entry(name):
 newer=name.startswith('phase')
 r,x=merge(name,'refined' if newer else 'team')
 standard=config()
 if newer:
  standard['pull15'].update(slope=.0015,after=25,max_xy=0)
 assert r['cfg']==standard
 return r,x
def onset(row,x):
 a=x['aux']
 m=row['detail']
 if not row['task'].startswith('pull'):
  assert not np.any(a[:,1:4])
  return []
 assert m['sense']=='body5'
 if row['task']=='pull15':
  vals=[]
  for t,width in ((12,5),(44,3)):
   index=np.flatnonzero(a[:,0]==t)
   if not len(index):continue
   k=int(index[0]);v=float(np.median(a[k-width:k,4]))
   val=m['adjust'][len(vals)]
   assert val[0]==t and abs(val[1]-v)<1.e-6
   vals.append(v)
  if len(vals)>=1:assert abs(m['light']-(1-smooth((vals[0]-.5)/.65)))<1e-6
  if len(vals)==2:assert abs(m['moderate']-(1-m['light'])*(1-smooth((vals[1]-2.55)/.46)))<1e-6
  return vals
 ix=np.flatnonzero(a[:,0]==55)
 if not len(ix):
  assert m['band_measurement'] is None
  return []
 k=int(ix[0]);v=float(np.median(a[k-6:k,4]))
 assert abs(v-m['band_measurement'])<1.e-6 and (1.1<=v<=3.35)==(m['band_trigger']==55)
 return [v]
def summary(rows):
 return dict(n=len(rows),roots=len(set(v['root'] for v in rows)),
        base=sum(v['K']for v in rows),team=sum(v['e12']for v in rows),
        rescue=sum(v['e12']and not v['K']for v in rows),loss=sum(v['K']and not v['e12']for v in rows),
        old_early=sum(v['K_delay']<0 for v in rows),early=sum(v['earliness_ms']>0 for v in rows),
        noearly_base=sum(v['K']and v['K_delay']>=0 for v in rows),
        noearly_team=sum(v['e12']and v['earliness_ms']<=0 for v in rows),
        new_early=sum(v['earliness_ms']>0 and v['K_delay']>=0 for v in rows),
        paired_changed=sum(v['changed']for v in rows))
def cut(source,name):
 if source.startswith('team'):
  return merge('teamcut'+source[-2:],name)
 if source.startswith(('stage','phase')):
  return merge('cut_'+source,name)
 i=int(source[-2:])
 if i in (5,8):return merge(f'ab{i:02}_'+name,name)
 if name=='clock' and i in (3,6):return merge(f'time{i:02}',name)
 if name in ('clock','analytic'):return merge(f'fill{i:02}',name)
 return None,None
def one(source,is_new,do_cuts):
 if is_new:
  a,b=merge(source,'K');r,x=entry(source)
  assert a['from_zero'] and a['origin']==0 and a['cfg']=={}
 else:
  i=int(source[-2:]);a,b=old(i)
  if source.startswith('team'):r,x=entry(source)
  else:
   r,x=merge(source,'forward')
   assert r['cfg']==config()['pull25'] and r['task']=='pull25'
  assert r['K_full']==a['full'] and r['K_trace']==a['trace']
 h=get(F/'jobs'/source/'native_plan.json')
 assert h['root']==r['root']==a['root'] and r['task']==a['task']
 assert r['from_zero'] and not r['truncated'] and r['origin']==0
 assert h['friction']==dict(lo=.1,mid=1.6,hi=3.2)[r['load']] and h['damping']==.3
 assert np.array_equal(x['image_sha'],b['image_sha']) and np.array_equal(x['exposure'],b['exposure'])
 n=min(len(x['applied']),len(b['applied']))
 cmd=first((x['applied'][:n]!=b['applied'][:n]).any(1));leg=first((x['low'][:n,2:14]!=0).any(1))
 t=min([v for v in (cmd,leg,n) if v is not None])
 assert np.array_equal(x['qpos'][:t+1],b['qpos'][:t+1]) and np.array_equal(x['qvel'][:t+1],b['qvel'][:t+1])
 assert np.array_equal(x['signals'][:10*t],b['signals'][:10*t])
 assert np.array_equal(x['sensor'][:t+1],b['sensor'][:t+1])
 if t==n:assert a['steps']==r['steps']and a['full']==r['full']
 if r['task'].startswith('push'):assert t==n
 result=check_summary(r,x)
 result.update(source=source,task=r['task'],load=r['load'],friction=h['friction'],K=a['full'],K_events=a['events'],K_trace=a['trace'],K_failure=a['failure'],
      K_delay=a['entry']['tick']*20-a['event_log'][1]['end_step']*2,changed=t<n,agreed_actions=t,ik_rejected=r['ikfail'],angle_max=r['max_angle'],steps=r['steps'],
      observations=onset(r,x),force=force(x,r) if r['task'].startswith('pull') and np.any(x['aux'][:,1:4]) else None,controls={})
 if do_cuts and r['task'].startswith('pull'):
  for label in controls:
   w,y=cut(source,label)
   if w is None:
    assert t==n and label in ('arm','no_leg','no_wheel')
    continue
   assert w['root']==r['root'] and w['load']==r['load']
   result['controls'][label]=dict(stats=check_summary(w,y),delta=compare(x,y))
 return result
def main():
 z=[]
 for i in range(12):
  name=('team' if i in (0,1,2,9,10,11)else 'frozen')+f'{i:02}'
  z.append(one(name,False,True))
 out=dict(old=summary(z),pairs=z,cfg=config())
 if '--fresh' in sys.argv:
  fresh=[one(f'stage{i:02}_{level}',True,'--cuts' in sys.argv)for i in range(8,16) for level in ('lo','mid','hi')]
  roots={v['root']for v in fresh}
  assert len(roots)==8 and roots.isdisjoint(r['root'] for r in z)
  olddev={get(F/'jobs'/f'new{i:02}_mid'/'native_plan.json')['root']for i in range(8)}
  assert not olddev&roots
  out.update(fresh=summary(fresh),new_pairs=fresh)
  for k in ('task','load'):out['by_'+k]={a:summary([v for v in fresh if v[k]==a])for a in sorted(set(r[k]for r in fresh))}
  if '--final' in sys.argv:
   last=[one(f'phase{i:02}_{level}',True,'--third-cuts' in sys.argv)for i in range(16,24)for level in ('lo','mid','hi')]
   third={v['root']for v in last}
   assert len(third)==8 and third.isdisjoint(roots|olddev|{r['root'] for r in z})
   # Check physical source identities across the D005 panels without the task goal.
   import hashlib
   physical=[]
   for j,tag in enumerate(('new','stage','phase')):
    for i in range(j*8,j*8+8):
     hashes=[]
     for level in ('lo','mid','hi'):
      f=F/'jobs'/f'{tag}{i:02}_{level}'/'K'/'trace.npz'
      with np.load(f,allow_pickle=False) as h:
       hashes.append(hashlib.sha256(h['qpos'][0].tobytes()+h['qvel'][0].tobytes()).hexdigest())
     assert len(set(hashes))==1
     physical.append(hashes[0])
   assert len(set(physical))==24
   out.update(refined=summary(last),refined_pairs=last,distinct_initial_states=physical)
   for k in ('task','load'):out['refined_by_'+k]={a:summary([v for v in last if v[k]==a])for a in sorted(set(r[k]for r in last))}
 print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
