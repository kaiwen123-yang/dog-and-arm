"""Read only attested D54 recordings. Compare matched solver initializations and make display bins."""
from pathlib import Path
import subprocess as sp,json,zlib,base64,csv,statistics as st
D=Path(__file__).parent
plans=[json.loads((D/k).read_bytes())['study'] for k in ('transfer_plan.json','seed_plan.json')]
source=r"""
import numpy as np,sys,zlib,json,hashlib,base64
from pathlib import Path
root=Path('/root/autodl-tmp')
def get(i,v):
 p=root/(dirs[1] if v=='RZ'else dirs[0]);src=p/'traces'/f'{i}-{v}.npz';r=json.loads((p/'results'/f'{i}-{v}.json').read_bytes())
 assert hashlib.sha256(src.read_bytes()).hexdigest()==r['trace_sha256']
 with np.load(src,allow_pickle=False)as f:
  return r,f['signals'],f['correction'],f['applied']
rows=[];curves={}
for i in range(128):
 z={}
 for v in (['RC','FX','RT','RZ'] if i in (1,6) else ['RT','RZ']):
  r,w,c,a=get(i,v)
  onset=np.flatnonzero(w[:,6]>.5)
  active=np.flatnonzero((w[:,4]==4)|(w[:,4]==5))
  pre=w[:,4]<4
  row=dict(i=i,method=v,task=r['task'],events=r['events'],e12=bool(r['full']),steps=len(w),enter_s=r['engage']*.02,
           first_both_s=(int(onset[0])+1)*.002 if len(onset)else None,
           bilateral_s=.002*len(onset),above6_ms=int(np.sum(w[:,0]>6)*2),peak=float(w[:,0].max()),peak_deg=float(w[:,3].max()),
           IK_rejections=r['details'].get('ikfail',0),open_max_tcp=float(w[active,1].max()*1000) if len(active)else None,
           ik_offset_max=float(c[:,4].max()),correction_over80mrad=int((c[:,4]>.08).sum()),ticks=len(c))
  z[v]=(row,w,c,a)
  if i in (1,6):
   # 100ms display windows only; include the maximum of the final partial window.
   agg=[]
   for k in range(0,len(w),50):
    u=w[k:k+50];agg.append([round((k+len(u))*.002,4),round(float(u[:,0].max()),5),round(float(u[-1,1])*1000,4),round(float(u[-1,3]),4),int(u[-1,4])])
   curves[f'{i}-{v}']=agg
 x=z['RZ'][3];y=z['RT'][3];n=min(len(x),len(y))
 delta=np.max(np.abs(x[:n,2:8]-y[:n,2:8]),axis=1)
 for k in ['RT','RZ']:
  q=z[k][0]
  for t,name in [(1.e-6,'1e6'),(.01,'1pct')]:
   diff=np.flatnonzero(delta>t);q['action_first_'+name+'_s']=int(diff[0])*.02 if len(diff) else None
  rows.append(q)
print(base64.b64encode(zlib.compress(json.dumps(dict(rows=rows,curves=curves),allow_nan=False).encode())).decode())
"""
b=sp.check_output(['ssh','d54','OPENBLAS_NUM_THREADS=1 ionice -c3 nice -n18 /root/miniconda3/bin/python -B -'],input=('dirs='+repr(plans)+'\n'+source).encode())
z=json.loads(zlib.decompress(base64.b64decode(b)))
with (D/'逆解分歧.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(z['rows'][0]));w.writeheader();w.writerows(z['rows'])
(D/'curve_display.json').write_text(json.dumps(z['curves'],separators=(',',':')),encoding='utf8')
for v in ['RT','RZ']:
 for outcome in [True,False]:
  rows=[q for q in z['rows'] if q['method']==v and q['e12']==outcome]
  if rows:
   print(v,outcome,len(rows),sum(q['IK_rejections']>0 for q in rows),sum(q['IK_rejections'] for q in rows),[st.median(q[k]for q in rows)for k in ['bilateral_s','peak_deg','ik_offset_max','correction_over80mrad']],sum(q['action_first_1pct_s']is not None for q in rows))

