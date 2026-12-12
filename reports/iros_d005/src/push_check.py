"""Recheck the supplemental push study independently, preserving prior panel identities."""
import numpy as np,json,hashlib
from native5_check import F,load,pair,read,sha
from fresh2_precision import compare
from fresh_check import grade,LEVELS
def main():
 p=F/'plans/28push.json'
 wave=read(p)
 rows=[];seen=set()
 for i in range(24):
  name=('new' if i<8 else 'stage' if i<16 else 'phase')+f'{i:02}_hi'
  seen.add(read(F/'jobs'/name/'result.json')['meta']['root'])
 assert len(seen)==24
 setting=None
 for i in (27,31,35,39):
  for l in ('hi','mid','lo'):
   k=f'push{i}_{l}'
   m,c,a=load(k+':K');v,r,b=load(k+':P0')
   assert m==v and m['source']==dict(index=i,load=l) and m['task']=='push25'
   assert m['friction']==LEVELS[l] and r['from_zero'] and c['from_zero']
   if setting is None:setting=r['cfg']
   assert setting==r['cfg'] and r['cfg']['sense']=='body5' and not c['cfg']
   assert m['root'] not in seen
   aux=b['aux'];t=np.flatnonzero(aux[:,0]==55)
   if len(t):
    j=int(t[0]);median=float(np.median(aux[j-6:j,4]))
    assert abs(r['detail']['band_measurement']-median)<1e-10
    assert r['detail']['band_trigger']==(55 if 3.45<=median<=7 else None)
   matched=[]
   for tag in (['clock45','analytic','arm'] if l=='hi' else ['clock45']):
    other,z,u=load('fixed_'+k+':'+tag)
    assert other==m
    if tag=='clock45':assert z['detail']['band_measurement']==4.5 and z['detail']['band_trigger']==55
    matched.append(dict(id=tag,outcome=grade(z,u,'push25'),match=compare(u,b)))
   rows.append(dict(key=k,level=l,root=m['root'],K=grade(c,a,'push25'),P0=grade(r,b,'push25'),match=compare(a,b),controls=matched))
 assert len({r['root'] for r in rows})==4
 diag=[]
 for i in (19,23):
  old,c,a=load(f'phase{i}_hi:K')
  new,r,b=load(f'pushreplay{i}:P0')
  assert old==new and r['cfg']==setting
  info=pair(f'postpush{i}:P0',f'pushreplay{i}:P0',True)
  assert info['identical_complete']
  control=[]
  for tag in ['analytic','clock','clock45','arm','no_leg','no_wheel']:
   z,h,u=load((f'fixed{i}:' if tag=='clock45' else f'pushcut{i}:')+tag)
   if tag=='clock':assert h['detail']['band_measurement']==2.2
   if tag=='clock45':assert h['detail']['band_measurement']==4.5 and h['detail']['band_trigger']==55
   assert z==new
   control.append(dict(id=tag,valid_for_clock_comparison=(tag!='clock'),outcome=grade(h,u,'push25'),match=compare(u,b)))
  diag.append(dict(index=i,K=grade(c,a,'push25'),P0=grade(r,b,'push25'),vs_K=compare(a,b),replay=info,ablations=control))
 return dict(plan_sha=sha(p),settings=setting,development_replay=diag,new_panel=rows,physics_steps=0,
    K=sum(r['K']['full'] for r in rows),P0=sum(r['P0']['full'] for r in rows),new_roots=4,
    gains=[r['key']for r in rows if r['P0']['full'] and not r['K']['full']],
    losses=[r['key']for r in rows if r['K']['full'] and not r['P0']['full']],
    new_violations=[r['key']for r in rows if set(r['P0']['violations'])-set(r['K']['violations'])],
    early=sum(r['P0']['early'] for r in rows),new_early=sum(r['P0']['early'] and not r['K']['early'] for r in rows))
if __name__=='__main__':print(json.dumps(main(),allow_nan=False))
