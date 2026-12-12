"""Independent counter of rejected IK solves and control changes. No integration.
Replay only historical on-board messages and exact rendered exposures up to and through the force peak.
"""
from native5_check import load,sha,F
from native5_source import st,configure
from team_run import build
import numpy as np
import json,hashlib,sys
def view(a,root):
 for row,h in zip(a['exposure'],a['image_sha']):
  t=int(row[0])
  for p in [p for bank in (F,F.parent/'iros-d004-20261212') for p in (bank/'renders'/root).glob(str(t)+'-*.npz')]:
   with np.load(p,allow_pickle=False) as archive:
    im=tuple(archive[k] for k in ('rgb','z','mask'))
   if hashlib.sha256(b''.join(q.tobytes() for q in im)).hexdigest()==h.decode():
    yield t,im
    break
  else:raise ValueError(('unavailable image',root,t))
@st.torch.no_grad()
def audit(key):
 meta,r,a=load(key+':team')
 w=st.n.World(st.rt.OLD9,meta['scene'])
 try:
  configure(w,meta)
  actor=build(w,dict(side=meta['scene']['side'],goal=meta['scene']['goal']),meta['params'],meta['arm'],meta['scale'],r['cfg'])
  solve=actor.ik.solve
  stats=[]
  def inspect(goal,orientation,seed,iterations=10):
   q,err,ang=solve(goal,orientation,seed,iterations=iterations)
   stats.append((actor.clock-1,err*1000,ang))
   return q,err,ang
  actor.ik.solve=inspect
  peak=int(a['signals'][:,1].argmax())
  frames=dict(view(a,r['root']))
  records=[];start=None;prior=None
  for i,row in enumerate(a['sensor']):
   if i>peak//10+2:break
   obs=dict(time=row[-2],image_t=row[-1],image=frames.get(i),p=row[:52].astype('f'),
            prev=row[52:75].astype('f'),executor=row[75:-2])
   before=actor.fail
   cmd,e,ok=actor.act(obs)
   assert np.array_equal(cmd.astype('f'),a['applied'][i]),(i,cmd,a['applied'][i])
   assert np.array_equal(actor.body_cmd,a['low'][i,:2])
   assert np.array_equal(e[:7],a['control'][i,8:15])
   denied=actor.fail>before
   if denied and start is None:start=i
   if not denied and start is not None:
    records.append(dict(first_reject=start,last_reject=i-1,first_accept=i,
                        change_rad=float(np.max(abs(cmd[2:8]-prior[2:8])*actor.scale)),
                        peak_minus_accept_ms=(peak-10*i)*2))
    start=None
   prior=cmd.copy()
  at=[dict(tick=i,relative=i-r['sw'],position_mm=float(err),angle_rad=float(ang),
           denied=bool(err>=2 or ang>=.03),force_peak_N=float(a['signals'][i*10:i*10+10,1].max()),
           arm_max_delta_rad=float(np.max(abs(a['control'][i,-7:-1]-a['control'][i-1,-7:-1])*actor.scale)))
      for i,err,ang in stats if abs(i-peak//10)<=5]
  return dict(key=key,checked_decisions=i+int(i==len(a['sensor'])-1),source_trace=r['trace'],peak_N=r['peak'],
    peak_substep_zero_based=peak,peak_relative_ms=2*(peak-10*r['sw']),original_full=r['full'],original_rejected_ticks=r['ikfail'],
    rejected_through_replay=actor.fail,rejection_runs=records,unclosed=start,around_peak=at)
 finally:
  w.close()
if __name__=='__main__':
 print(json.dumps(dict(physics_steps=0,training_updates=0,rows=[audit(k) for k in sys.argv[1:]]),allow_nan=False))
