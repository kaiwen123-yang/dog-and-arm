"""Idempotent evidence check. No job creation, retries, mutation of receipts, or database access."""
from ledger import *
import proximity as pr
def auxiliary():
 spec=read(pr.P/'plan.json');details=read(pr.P/'scores.json');r=read(pr.P/'complete.json')
 assert rt.sha(pr.P/'scores.json')==r['scores'] and details['exact']==3 and rt.sha(pr.__file__)==spec['script']
 ids=set();models=[];x=pr.reference(8)[0]
 for item in spec['train']:
  assert pr.reference(int(item['key'].split('-')[1]))[2]==item
  ids.add(item['physical'])
 assert len(ids)==32 and sum(z['n'] for z in spec['train'])==r['n']
 for seed in SEEDS:
  p=pr.P/f'{seed}.pt';b=torch.load(p,map_location='cpu',weights_only=True)
  assert b['updates']==pr.N and b['plan']==rt.sha(pr.P/'plan.json') and rt.sha(p)==read(pr.P/f'{seed}.progress.json')['sha']
  m=pr.net();m.load_state_dict(b['model']);m.eval()
  with torch.no_grad():assert torch.equal(pr.predict(m,b,x[:32]),b['anchor'])
  models.append((m,b))
 assert not ids.intersection({q['root'] for q in details['data']['unseen_clean']})
 if 'geo2' not in details['data'] and read(T/'geo2/state.json')['state']=='complete':
  with torch.no_grad():details['data']['geo2']=pr.score_set(models,[pr.observed(p.parent) for p in sorted((T/'geo2').glob('*/result.json'))])
 res={}
 for name,rows in details['data'].items():
  assert ids.isdisjoint(v['root'] for v in rows)
  g=[v for v in rows if v['seed']=='ensemble']
  res[name]=dict(roots=len({v['root'] for v in g}),episodes=len(g),triggers=sum(v['first_tick'] is not None for v in g),false_first=sum(v['false_first'] for v in g),**{k:sum(v[k] for v in g) for k in ('tp','fp','fn','tn')})
 return dict(complete=r,exact=details['exact'],sha=[rt.sha(pr.P/f'{k}.pt') for k in SEEDS],groups=res,raw=details['data'])
def block_reasons(folder):
 from scripts.mm10.learning10 import FK
 from learning.b0.physics import ActionMap
 out={}
 for p in sorted(folder.glob('*-remeasure/result.json')):
  r=read(p);side=r['task'][:-2];m=FK(side).m;mp=ActionMap(m);j=m.joint('piper_gripper_joint2')
  trigger=r['first_trigger']
  if trigger is None:out[r['key']]=dict(reason='no_trigger');continue
  with np.load(p.parent/'trace.npz') as f:
   s=f['sensor'];u=f['applied'];v=f['qvel'];wave=f['wave']
  log=r['branch_log'];stops=[z['tick'] for z in log if z.get('state') in ('LOAD_UNKNOWN','STOP')]
  goal=log[0].get('route_goals');first=next((z['tick']-trigger for z in log if z['reason']=='approved_return_step'),None)
  blocked=[]
  if stops:
   k=stops[0]
   for i in range(k-10,k+1):
    gap=s[i,13];request=.05+.05*float(u[i-1,8]);speed=float(np.float32(v[i,mp.dof[-1]]-v[i,int(j.dofadr[0])]))
    limits=dict(stale=not s[i,2],jaw=min(gap,request)<=.07,jaw_track=abs(gap-request)>=.004,jaw_speed=abs(speed)>=.01,tool_gap=s[i,12]<=.055,innovation=s[i,11]>=.04)
    if any(limits.values()):
     blocked.append(dict(tick=i,limits=[q for q,b in limits.items() if b],jaw_speed_mm_s=1000*speed,tcp_est_mm=1000*s[i,12],measured_N=float(wave[i*10,7])))
  out[r['key']]=dict(trigger=trigger,steps_to_first_return=first,goals=goal,min_clear_ticks=first+goal if first is not None and goal else None,stop=stops[0] if stops else None,blockers=blocked)
 return out
def main():
 partial='--partial' in sys.argv
 with open(T/'verify.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  report=audit(partial);r=auxiliary();report['proximity']=r
  report['position_head_updates']=report['training']['updates']
  report['all_updates']=report['position_head_updates']+r['complete']['updates']
  report['script']=rt.sha(__file__);report['blocked']={name:block_reasons(T/name) for name in ['sup1','sup2']}
  report['finished']=now()
  report['files']={f.name:rt.sha(f) for f in sorted((T/'src').glob('*.py'))}
  path=T/('check.json' if partial else 'verified.json')
  if not partial and path.exists():
   old=read(path);assert all(report[k]==old[k] for k in ['totals','all_updates','lanes','files'])
  else:put(path,report)
  print(json.dumps(dict(path=str(path),digest=rt.sha(path),at=report['finished'],counts=report['totals'],updates=report['all_updates'],roots=report['unique_native_roots'],p1=r['groups'])))
if __name__=='__main__':main()
