"""D002 complete roll-up. Refuse incomplete dispatches and changed identities."""
from compare import *
from datetime import datetime
import fcntl,sys,io
def stamp():return datetime.now().astimezone().isoformat()
def rootid(s):return (s['side'],s['goal'],*[s['perturbation'][k] for k in ('dx','dy','yaw')])
def allscenes(plan):
 ss=plan.get('scenes',plan.get('native',{}).get('draws',[]));return list(ss.values()) if isinstance(ss,dict) else ss
def validate_splits(names):
 old=set()
 for lane in read(T/'verified.json')['lanes']:
  old.update(map(rootid,allscenes(read(T/lane/'plan.json'))))
 for k in ['train','engineering','diagnostic','dev']:
  old.update(map(rootid,read(T.parent/'mm09-20261210/splits'/(k+'.json'))))
 old.update(map(rootid,read(T.parent/'iros-door-transfer-20261212-01a2680e/scenes.json')))
 old.update(map(rootid,read(T.parent/'mm08-20261210/splits/train.json')))
 blocks={};rootlist={}
 for name in names:
  d=V/name;plan=read(d/'plan.json')
  assert plan['scenes']==read(d/'scenes.json')
  roots=frozenset(map(rootid,allscenes(plan)))
  assert len(roots)==4 and roots.isdisjoint(old)
  for prev in blocks:assert prev==roots or prev.isdisjoint(roots)
  blocks.setdefault(roots,[]).append(name)
  rootlist[name]=sorted(roots)
 return dict(independent_native_roots=sum(map(len,blocks)),blocks=list(blocks.values()),old_keys_checked=len(old),roots=rootlist)
def split_by_method(report):
 comp={}
 for method in ('G','K'):
  rr=[z for z in report['rows'] if z['job']['controller']==method]
  comp[method]=dict(total=group(rr),by_load={l:group([z for z in rr if z['job']['load']==l]) for l in ['lo','mid','hi']})
 return comp
def check_joined(d,rows):
 parent=V/'newpanel';cases=[]
 for v in rows:
  if v['job']['mode']!='recover':continue
  k=v['job']['scene']+'_mid_K';ref=read(parent/k/'result.json');p=raw(parent/k);a=raw(d/v['key'])
  t=v['detail']['trigger'];n=t if t is not None else min(len(a['control']),len(p['control']))
  assert v['root']==ref['root'] and ref['job']['load']==v['job']['load']
  for item,stop in [('qpos',n+1),('qvel',n+1),('applied',n),('signals',n*10)]:
   assert same(p[item][:stop],a[item][:stop]),(v['key'],item)
  assert same(p['image_sha'],a['image_sha'][:len(p['image_sha'])])
  first=v['detail']['retry'];grab=v['phases'][3] if v['events']>=4 else None
  cases.append(dict(task=v['task'],no_error_K=ref['full'],pulse_and_recover=v['full'],matched_prefix=n,retry_tick=first,grip_step=grab,gripped_after_retry=first is not None and grab is not None and grab>first*10))
 return cases
def timelines(rr):
 events=[]
 for r in rr:
  q=r['detail'];g=q.get('retry');grip=r['phases'][3] if r['events']>=4 else None
  events.append(dict(key=r['key'],task=r['task'],mode=r['job']['mode'],pulse=r['job']['fault'],early=bool(r['entry'] and r['entry']['early']),permit=q['permit'],trigger=q['trigger'],approved_return=q['start_return'],clear_mark=q['cleared'],remeasured=q['remeasured'],reapproved=q['accepted'],retry=g,grasp_after_retry=bool(g is not None and grip and grip>g*10),recovered=bool(g is not None and r['full']),E12=r['full'],reason=q['lock_reason'],failure=r['failure']))
 return events
def main():
 names=sorted(p.parent.name for p in V.glob('*/state.json'))
 assert set(names)==set(p.parent.name for p in V.glob('*/plan.json'))
 assert all(read(V/k/'state.json')['state']=='complete' for k in names)
 out=dict(version='IROS-D002',at=stamp(),base=sha(T/'verified.json'),hardware=False,training_updates=0,station_expansion=0,splits=validate_splits(names),panels={})
 for name in names:
  r=inspect(V/name)
  if name=='newpanel':
   r['methods']=split_by_method(r)
   for row in r['rows']:
    if row['job']['controller']=='K':
     k=row['key'][:-1]+'G';r['pairs'].append(contrast(V/name/k,V/name/row['key'],row))
  if name in ('center1','grip1','pace1'):
   r['vs_regular']=[contrast(V/'reg1'/(v['key'][:-1]+'K'),V/name/v['key'],v) for v in r['rows']]
  if name=='joint':r['coupled']=check_joined(V/name,r['rows'])
  if 'recover' in r:r['timeline']=timelines(r['rows'])
  r['early']=sum(int(z['entry']['early']) for z in r['rows'] if z['entry'])
  r['receipt_sha']={p.parent.name:sha(p) for p in sorted((V/name).glob('*/result.json'))}
  out['panels'][name]=r;print(stamp(),name,r['summary'],flush=True)
 out['totals']={k:sum(r['summary'][k] for r in out['panels'].values()) for k in ['n','decisions','steps']}
 assert len(list(V.glob('*/*/issued.json')))==out['totals']['n']==len(list(V.glob('*/*/result.json')))
 out['sources']={p.name:sha(p) for p in (V/'src').glob('*') if p.is_file()}
 out['effort_diagnostic']=read(V/'audits/observer_robot_frame.json')
 out['finished']=stamp()
 path=V/'verified.json'
 if path.exists():
  prior=read(path)
  assert all(prior[k]==out[k] for k in ['totals','panels','sources','splits'])
 else:pack(path,out)
 print(out['totals'],sha(path),flush=True)
if __name__=='__main__':
 with open(V/'verify.lock','a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
