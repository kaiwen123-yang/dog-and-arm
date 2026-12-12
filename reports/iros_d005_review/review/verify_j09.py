"""Independent audit of the standalone J09 probe across all legacy 15-degree pulls.
After D005 environment is loaded, use python -B verify_j09.py.
"""
from causal_joint import *
def main():
 cfg=None;out=[]
 for i in (0,1,2,9,10,11):
  r,x=merge(f'j09_{i:02}','J09')
  assert r['from_zero'] and r['origin']==0
  if cfg is None:cfg=r['cfg']
  assert r['cfg']==cfg
  h=get(R/'src/panel.json')['K'][i]
  k=V/h['origin']/h['key']
  base=get(k/'result.json')
  assert base['root']==r['root'] and h['trace']==r['K_trace']==base['trace']
  b=trace(k,h['trace'])
  a=check_summary(r,x)
  a.update(id=i,force=force(x,r),K=base['full'],K_events=base['events'],K_trace=base['trace'],ikfail=r['ikfail'],
           loaded_peak_N=r['loaded_peak'],load_start_s=r['event_log'][3]['time_s'],max_angle=r['max_angle'],load_gate=r['detail']['firstforce'],
           activation=r['detail']['firstbody'],steps=r['steps'],controls={})
  n=min(len(x['control']),len(b['control']))
  t=first((x['applied'][:n]!=b['applied'][:n]).any(1))
  assert np.array_equal(x['sensor'][:t+1],b['sensor'][:t+1])
  assert np.array_equal(x['signals'][:10*t],b['signals'][:10*t])
  a['first_vs_K']=t
  if i in (0,9):
   same,prev=merge(f'h3_{i:02}_8','J09')
   assert same['cfg']==r['cfg'] and same['root']==r['root']
   assert all(np.array_equal(x[col],prev[col]) for col in ['applied','drive','low','qpos','qvel','sensor','signals'])
   a['full_reproduces_fork']=True
   for j,tag in enumerate(('clock','no_leg','no_wheel','arm','analytic','none')):
    v,z=merge(f'jcompare{i:02}_{j}',tag)
    assert v['K_trace']==r['K_trace'] and v['root']==r['root']
    a['controls'][tag]=dict(stats=check_summary(v,z),delta=compare(x,z))
   sw=r['sw'];loaded=np.isin(x['signals'][::10,0],[4,5])
   tt=np.where(loaded)[0];kk=np.where(tt>sw)[0]
   a['timeseries']=dict(t=((tt-sw)*.02).round(4).tolist(),tcp_mm=(x['signals'][tt*10,2]*1e3).round(6).tolist(),
     door=x['signals'][tt*10,3].round(5).tolist(),net=x['signals'][tt*10,1].round(6).tolist(),
     estimate=x['aux'][tt,4].round(6).tolist(),leg=x['low'][tt,:2].round(8).tolist(),
     vx=x['applied'][tt,0].round(6).tolist(),pitch=x['low'][tt,1].round(8).tolist())
  out.append(a)
 print(json.dumps(dict(rows=out,cfg=cfg),allow_nan=False))
if __name__=='__main__':main()
