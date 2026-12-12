"""Cross-lane accounting, offline only. Never writes to the original trees or to any job directory."""
from native2 import *
from refit import A,items,collect
import entry_audit, mech_report, sup_audit, sup_recheck, verify_geo, io,contextlib
from collections import defaultdict
def paired():
 result=verify_geo.verify(T/'geo2');groups=defaultdict(dict)
 for row in result['data']:
  key=row['key'];p=T/'geo2'/key;r=read(p/'result.json')
  groups[(r['task'],r['condition'])][r['registration']]=(p,r)
 pairs=[]
 for (task,condition),g in groups.items():
  if len(g)!=2:continue
  (p,a),(q,b)=g['G'],g['H2']
  assert a['root']==b['root'] and (a['entry'] is None)==(b['entry'] is None)
  tick=a['entry']['tick'] if a['entry'] else min(a['decisions'],b['decisions'])
  with np.load(p/'trace.npz') as x,np.load(q/'trace.npz') as y:
   for field,count in [('qpos',tick+1),('qvel',tick+1),('applied',tick),('signals',10*tick),('exposure',tick//5+1)]:
    assert np.array_equal(x[field][:count],y[field][:count]),(field,p,q)
   n=min(len(x['applied']),len(y['applied']));diff=np.flatnonzero((x['applied'][:n]!=y['applied'][:n]).any(1))
   if a['entry']:
    assert tick==b['entry']['tick'] and np.allclose(x['exposure'][-1,33:].reshape(3,6).mean(0)[:2]-np.array(a['entry']['prediction'])[:2],b['entry']['xy_offset'],atol=1e-6)
   pairs.append(dict(task=task,condition=condition,permit=tick if a['entry'] else None,first_diff=int(diff[0]) if len(diff) else None,geo_full=a['full'],h2_full=b['full'],geo_failure=a['failure'],h2_failure=b['failure'],delta=int(b['full'])-int(a['full'])))
 result['pairs']=pairs;return result
def sup(name,partial):
 folder=T/name;check=sup_audit.audit(folder,partial)
 fd=io.StringIO()
 with contextlib.redirect_stdout(fd):sup_recheck.main(folder,partial)
 check['rechecked']=json.loads(fd.getvalue());rows=[]
 for f in sorted(folder.glob('*/result.json')):
  row=read(f)
  if row['key'] not in check['details']:continue
  rows.append({k:row.get(k) for k in ['key','task','events','full','failure','injected','first_armed','first_trigger','trigger_in_zone','failed_500ms','failed_2s','first_arm_jump','early','locked','branch_log','retract','cleared','reselected','accepted','retry']})
 check['rows']=rows
 return check
def audit(partial):
 report=dict(at=now(),complete=not partial,source=rev,sha=rt.sha(__file__),decision='D001',hardware=False,official=False)
 totals={};reserved=set();executed=set()
 for name in ['native1','native2','entry1','sup1','sup2','mech','geo1','geo2']:
  d=T/name;plan=read(d/'plan.json');digest=rt.sha(d/'plan.json');state0=read(d/'state.json')
  scenes=plan['native']['draws'] if name=='mech' else plan['scenes']
  family=list(scenes.values()) if isinstance(scenes,dict) else scenes
  keys=set(fingerprint(x) for x in family)
  assert len(keys)==len(family) and keys.isdisjoint(reserved);reserved.update(keys)
  if not partial:assert name=='native1' or state0['state']=='complete'
  found=list(d.glob('**/issued.json'));results=[]
  for p in found:
   assert read(p)['plan']==digest
   if partial and not (p.parent/'result.json').exists():continue
   r=read(p.parent/'result.json');assert r['plan']==digest and r['trace']==rt.sha(p.parent/'trace.npz')
   if name=='mech':f=fingerprint(family[r['i']])
   else:f=r['root']
   assert f in keys;executed.add(f);results.append(r)
  cnt=dict(issued=len(found),done=len(results),steps=sum(r['steps'] for r in results),decisions=sum(r['decisions'] for r in results),full=sum(int(r.get('full',False)) for r in results),denominator=sum(int('full' in r) for r in results),plan=digest,frames=sum(r['frames'] for r in results),state=state0['state'])
  if not partial:
   for key in ['done','steps','decisions','full','denominator']:assert cnt[key]==state0[key],(name,key)
  totals[name]=cnt
 report['lanes']=totals;report['unique_native_roots']=len(executed);report['reserved_roots']=len(reserved)
 report['totals']={field:sum(r[field] for r in totals.values()) for field in ['steps','decisions','issued','done']}
 used=set()
 for split in ['train','cal','validation']:
  pack=collect(split);roots=[m['root'] for m,_,_ in pack];assert set(roots).isdisjoint(used);used.update(roots)
  report[split]=dict(roots=len(roots),frames=sum(len(x) for _,x,_ in pack))
 hp=read(D/'plan.json');assert hp['script']==rt.sha(T/'src/learn.py') and read(A/'plan.json')['code']==rt.sha(T/'src/refit.py')
 assert read(D/'complete.json')['audit']==rt.sha(D/'audit.json') and read(A/'complete.json')['sha']==rt.sha(A/'validation.json')
 hk=read(D/'audit.json')['scores'];assert all(a['exact'] and a['sha']==rt.sha(D/f"{a['seed']}.pt") for a in hk)
 assert read(A/'reload.json')['sha']==[rt.sha(A/f'{s}.pt') for s in SEEDS]
 report['training']=dict(h1=read(D/'complete.json'),h2=read(A/'complete.json'),seeds=list(SEEDS),h1_sha=[a['sha'] for a in hk],h2_sha=read(A/'reload.json')['sha'],updates=sum(read(folder/f'{s}.progress.json')['updates'] for folder in (A,D) for s in SEEDS))
 report['comparison']={k:{key:z for key,z in v.items() if key!='roots'} for k,v in read(A/'validation.json').items()}
 report['entry']=entry_audit.audit();report['geo1']=verify_geo.verify(T/'geo1');report['geo2']=paired()
 for name in ('sup1','sup2'):report[name]=sup(name,partial)
 if (T/'contact_diag/summary.json').exists():
  contact=read(T/'contact_diag/summary.json')
  assert all(rt.sha(T/'contact_diag'/z['k']/'trace.npz')==z['trace'] for z in contact['roots'])
  report['contact_diag']=contact
 report['mechanical']=mech_report.collect(T/'mech',True)
 if not partial:
  assert len(report['geo2']['pairs'])==8 and len(report['entry'])==4 and report['contact_diag']['frames']>0
  assert all(r['done']==r['issued'] for r in totals.values()) and report['training']['updates']==9216
 report['verified_at']=now()
 return report
if __name__=='__main__':
 partial='--partial' in sys.argv
 with open(T/'verify.lock','a') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  m=audit(partial);path=T/('partial.json' if partial else 'verified.json')
  if not partial and path.exists():
   seen=read(path)
   assert all(seen[k]==m[k] for k in ['totals','lanes','training'])
  else:put(path,m)
  print(json.dumps(dict(path=str(path),digest=rt.sha(path),steps=m['totals'],n_roots=m['unique_native_roots'],paired=m['geo2']['pairs'])))
