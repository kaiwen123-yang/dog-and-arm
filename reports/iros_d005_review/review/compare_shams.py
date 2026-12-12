"""Compare identical-initial-state controls, including negative observations. Read-only on D54."""
from causal_joint import *
def cases():
 for i in range(12):
  base=get(R/'src/panel.json')['K'][i]
  yield f'frozen{i:02}',{'clock':f'time{i:02}'if base['load']=='hi' else (f'ab{i:02}_clock'if i in (5,8) else f'fill{i:02}'),
    'analytic':f'ab{i:02}_analytic'if i in (5,8) else f'fill{i:02}'},'old'
 for i in (0,1,4,5):
  for lev in ('lo','mid','hi'):
   k=f'new{i:02}_{lev}'
   yield k,dict.fromkeys(('clock','analytic','arm','no_leg','no_wheel') if lev=='mid'else ('clock','analytic'),'audit_'+k),'new'
 for a in ('15','25'):
  for lev in ('low','mid','high'):
   k=f'counter_pull{a}_{lev}'
   yield k,{'clock':k},'counter'
def main():
 out=[]
 for k,comps,group in cases():
  r,x=merge(k,'forward')
  info=get(F/'jobs'/k/'native_plan.json')
  trials={}
  for name,src in comps.items():
   s,y=merge(src,name)
   assert s['root']==r['root'] and r['task']==s['task'] and r['load']==s['load']
   meta=get(F/'jobs'/src/'native_plan.json')
   assert all(info[q]==meta[q] for q in ('friction','damping','phase','params','scale','arm','scene'))
   if name in ('clock','analytic'):assert {**r['cfg'],'sense':name}==s['cfg']
   a=compare(x,y)
   n=min(len(x['sensor']),len(y['sensor']))
   t=min([u for u in [a['first_wheel_tick'],a['first_arm_tick'],a['first_leg_tick'],n] if u is not None])
   assert np.array_equal(x['sensor'][:t],y['sensor'][:t])
   trials[name]=dict(full=s['full'],events=s['events'],violations=s['violations'],observed=s['detail'].get('band_measurement'),same=a['physical_identical'],first_drive_delta=a['first_drive_substep'],hash=s['trace'])
  out.append(dict(group=group,key=k,task=r['task'],root=r['root'],load=info['friction'],E=r['events'],joint=r['full'],trace=r['trace'],early=r['early'],observed=r['detail']['band_measurement'],methods=trials))
 print(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
