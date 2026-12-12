"""Prove the new recovery rate limiter leaves each unaffected measured trajectory intact."""
from ik_observer import view,configure,st,load,np
from catch_run import build
from native5_check import read,F
from pathlib import Path
import json
@st.torch.no_grad()
def replay(key,locked):
 meta,r,a=load(key+':team')
 assert r['task']=='pull15'
 assert r['ikfail']<locked['pull15']['after']
 w=st.n.World(st.rt.OLD9,meta['scene'])
 try:
  configure(w,meta)
  m=build(w,dict(side=meta['scene']['side'],goal=meta['scene']['goal']),meta['params'],meta['arm'],meta['scale'],locked)
  frames=dict(view(a,r['root']))
  for i,row in enumerate(a['sensor']):
   o=dict(time=row[-2],image_t=row[-1],image=frames.get(i),p=row[:52].astype('f'),prev=row[52:75].astype('f'),executor=row[75:-2])
   cmd,e,ok=m.act(o)
   assert np.array_equal(cmd,a['control'][i,-9:]) and np.array_equal(e[:7],a['control'][i,8:15]),(key,i)
   assert np.array_equal(m.body_cmd,a['low'][i,:2]) and np.array_equal(m.diag(),a['aux'][i]),(key,i)
  assert m.catch_count==0 and m.fail==r['ikfail']
  return dict(job=key,trace=r['trace'],equal_command_and_body=True,decisions=len(a['sensor']),full=r['full'],ikfail=r['ikfail'],consecutive_max=m.longest,limited=m.catch_count)
 finally:w.close()
def main():
 cfg=read(F/'plans/24refine.json')['tasks']['phase16_lo']['candidates'][1].copy();cfg.pop('id')
 old=read(F/'plans/20transfer.json')['tasks']['stage08_mid']['candidates'][1].copy();old.pop('id')
 assert cfg['pull25']==old['pull25'] and cfg['push']==old['push']
 assert dict(old['pull15'],after=25,slope=.0015,max_xy=0)==cfg['pull15']
 jobs=['team%02d'%i for i in [0,1,2,9,10,11]]+['stage08_'+a for a in ('lo','mid','hi')]
 rows=[replay(k,cfg) for k in jobs]
 print(json.dumps(dict(rows=rows,physics_steps=0,training_updates=0,total=sum(x['decisions'] for x in rows),
  note='Exact full request and posture replay on authenticated historical sensor histories. No physics for identical control. Three changed cases are separate new full simulations, never substituted into the first results.')))
if __name__=='__main__':main()
