"""Read saved controls and poses. No integration or controller calls."""
import motion as a
from motion import np, json,Path
from collections import Counter
out={}
for f in sorted((a.new/'receipts').glob('replay-*.json')):
 r=a.read(f)
 m,d,site,handle,joint=a.binding('pull' if r['task'].startswith('pull') else 'push')
 wheels=[i for i,j in enumerate(m.actuator_trnid[:,0]) if m.joint(j).name.endswith('_FOOT_JOINT')]
 assert wheels==[3,7,11,15]
 x=np.load(a.new/'films'/(r['id']+'.npz'))['sample']
 y=np.load(a.new/'snapshots'/(r['id']+'.npz'))['door']
 assert a.hashlib.sha256(x.tobytes()).hexdigest()==r['physical_sha']
 st=r['opening']
 end=next((int(round(t*500)) for k,t in r['events'] if k=='open'),r['steps'])
 z=x[(x[:,0]>=st)&(x[:,0]<end)]
 ids=z[:,0].astype(int)-st
 assert np.array_equal(y[ids,0],ids)
 pred=[]
 for q in z[:,1:33]:
  d.qpos[:]=q
  a.mj.mj_kinematics(m,d)
  pred.append(np.linalg.norm(d.site_xpos[site]-d.site_xpos[handle])*1000)
 err=np.max(abs(y[ids,4]-pred))
 assert err<.0002
 speed=z[:,np.array(wheels)+33]
 out[f.stem]=dict(n=len(z),max_fk_gap_err_mm=float(err),wheel_command_nonzero=int(np.count_nonzero(np.max(abs(speed),axis=1))),
   max_abs_wheel_command=float(np.max(abs(speed))),min_finger_normals=z[:,60:62].min(0).tolist(),
   min_wheel_normal=float(z[:,56:60].min()),raw_peak_door_N=r['peak_N'],raw_peak_grip_mm=r['tcp_mm'],pose_peak=r['pose_peak'])
for item in ('panel41_hi/policy','panel45_hi/policy','old03_hybrid/hybrid'):
 p=a.home/'iros-d006-20261212/jobs'/item
 if not p.is_dir():continue
 r=a.read(p/'result.json')
 with np.load(p/'trace.npz') as z:
  t=z['signals'][:,0]==4
  v=z['drive'][t][:,wheels]
  assert np.max(abs(v))<100
  out[item]=dict(n=len(v),wheel_command_nonzero=int(np.count_nonzero(np.max(abs(v),axis=1))),max_abs_wheel_command=float(np.max(abs(v))))
print(json.dumps(out,indent=2))
