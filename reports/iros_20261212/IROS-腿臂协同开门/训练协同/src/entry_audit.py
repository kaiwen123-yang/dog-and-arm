"""Read-only physics audit and optional static exposure reconstruction. No action calls."""
from native2 import *
from depth_pose import DepthPose
def audit():
 d=T/'entry1';plan=read(d/'plan.json');digest=rt.sha(d/'plan.json');out=[]
 for k,s in plan['scenes'].items():
  if not all((d/(k+'_'+arm)/'result.json').exists() for arm in ['prior','veto']):continue
  rows=[];traces=[]
  for arm in ['prior','veto']:
   p=d/(k+'_'+arm);r=read(p/'result.json')
   assert r['plan']==digest and read(p/'issued.json')['plan']==digest and rt.sha(p/'trace.npz')==r['trace'] and fingerprint(s)==r['root']
   with np.load(p/'trace.npz',allow_pickle=False) as z:
    t={key:z[key] for key in z.files}
   assert all(np.isfinite(q).all() for q in t.values())
   assert len(t['signals'])==r['steps'] and len(t['control'])==len(t['applied'])==r['decisions']==r['hidden_invariance']
   assert len(t['qpos'])==len(t['qvel'])==r['decisions']+1
   assert np.array_equal(t['exposure'][:,0],np.arange(0,r['decisions'],5))
   assert r['full']==(r['events']==12 and not r['failure'])
   assert len(r['event_log'])==r['events'] and [e['phase'] for e in r['event_log']]==list(n.PHASES[:r['events']])
   entry=r['entry'][0] if r['entry'] else None
   rows.append(dict(arm=arm,permit=entry,revokes=r['revokes'],vetoes=r['vetoes'],failure=r['failure'],events=r['events'],full=r['full'],peak=r['peak'],steps=r['steps'],decisions=r['decisions']))
   traces.append(t)
  length=min(len(q['applied']) for q in traces)
  diff=np.flatnonzero((traces[0]['applied'][:length]!=traces[1]['applied'][:length]).any(1));cut=int(diff[0]) if len(diff) else length
  for field,count in [('qpos',cut+1),('qvel',cut+1),('signals',10*cut)]:
   assert np.array_equal(traces[0][field][:count],traces[1][field][:count])
  out.append(dict(root=k,task=r['task'],first_difference=cut if len(diff) else None,identical=r['decisions']==rows[0]['decisions'] and not len(diff) and rows[0]['steps']==r['steps'],rows=rows))
 return out
def replay():
 d=T/'entry1';dest=T/'depth_diag';dest.mkdir(exist_ok=True)
 with open(dest/'writer.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  plan=read(d/'plan.json')
  seal(dest/'plan.json',dict(parent=rt.sha(d/'plan.json'),pose=rt.sha(T/'src/depth_pose.py'),code=rt.sha(__file__),selection='original arm every third exposure through first permit or end, checked pre-command qpos/qvel only',steps=0))
  for k,s in plan['scenes'].items():
   p=d/(k+'_prior');dst=dest/(k+'.json')
   if dst.exists():continue
   while not (p/'result.json').exists():
    assert read(d/'state.json')['state'] in ['running','started'];time.sleep(5)
   r=read(p/'result.json');assert r['trace']==rt.sha(p/'trace.npz')
   with np.load(p/'trace.npz') as z:q,v,img=z['qpos'],z['qvel'],z['exposure']
   w=n.World(rt.OLD9,s);sensor=w.writer.sensors;algo=DepthPose(s['side']);rows=[]
   try:
    until=r['entry'][0]['tick'] if r['entry'] else int(img[-1,0])
    for exposure in img[::3]:
     tick=int(exposure[0])
     if tick>until:break
     x=sensor.proprio(q[tick],v[tick]);_,z,mask=sensor.image(q[tick],v[tick])
     predicted=algo.estimate(x,z,mask)
     bias=None
     if predicted is not None:bias=(predicted-exposure[4:10])*np.array([1000,1000,180/np.pi,1000,1000,1000])
     rows.append(dict(tick=tick,near=bool(np.linalg.norm(exposure[4:6])<.05),visible=int(exposure[1]),error=bias))
    assert not w.tick and not w.j.steps
    put(dst,dict(root=k,parent=r['trace'],steps=0,task=r['task'],at=now(),rows=rows))
   finally:w.close()
   print(k,stats(rows),flush=True)
  allrows=[v for k in plan['scenes'] for v in read(dest/(k+'.json'))['rows']]
  put(dest/'summary.json',dict(all=stats(allrows),near=stats([v for v in allrows if v['near']]),steps=0,at=now()))
def stats(rows):
 a=np.array([r['error'] for r in rows if r['error'] is not None])
 return dict(n=len(rows),valid=len(a),mean_signed=a.mean(0) if len(a) else None,p95=np.quantile(np.c_[np.linalg.norm(a[:,:2],axis=1),abs(a[:,2]),np.linalg.norm(a[:,3:],axis=1)],.95,axis=0) if len(a) else None)
if __name__=='__main__':
 if 'reproject' in sys.argv:replay()
 else:print(json.dumps(audit(),default=lambda a:a.tolist()))
