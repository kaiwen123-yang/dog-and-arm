"""Independent D006 appendix recheck. No new episodes or parameter changes."""
from n6_check import load,G,read,np,compare
import json,collections
def smooth(x):
 x=np.clip(x,0.,1.)
 return x**3*(10.+x*(-15.+6.*x))
def check(meta,r,a):
 assert r['mode']=='full' and not r['truncated'] and r['task']=='pull25'
 x=a['aux'];f=a['signals'];c=r['cfg'];d=r['detail'];s=r['sw']
 assert s is not None
 t=x[:,0];u=t+np.r_[0,x[:-1,7]]
 v=np.clip(np.diff(u,prepend=u[0]),1.,2.5)
 D=np.r_[0,x[:-1,28]]
 method=c.get('timing','prior')
 advance=0 if method=='prior' else 6 if method=='fixed6' else 4*smooth((D-6.6)/1.8)+4*smooth((D-8.)/1.)
 start=np.maximum(324.,342.-v*advance)
 h=np.flatnonzero((t>=0)&(u>=start)&(t<d['begin6']-d['begin4']))
 assert c['relief']==8 and c['duration']==16
 assert np.max(abs(x[:,34]))<=8.000001
 indices=np.flatnonzero(x[:,34]>1e-10)
 obs=dict(trigger=None,delivered=None,expected_lead=None,feedback_mm=None)
 if h.size:
  i=int(h[0])
  assert d['unload_start']==i-s and abs(d['unload_fraction']-smooth((x[i-1,5]-1.2)/1.9))<1e-9
  if method!='prior':
   assert d['lead_trigger']['tick']==i and abs(d['lead_trigger']['threshold']-start[i])<1e-8
  obs=dict(trigger=i-s,delivered=int(indices[0]-s) if len(indices) else None,expected_lead=float((342-start[i])/v[i]),feedback_mm=float(D[i]))
 else:assert d['unload_start'] is None
 active=np.isin(f[:,0],(4,5));z=f[active]
 j=int(np.argmax(z[:,2]));rel=f[f[:,0]==6,1]
 return dict(**obs,task=r['task'],root=r['root'],load=meta['load'],E12=r['full'],clean=r['clean_full'],early=r['early'],
  pose_limit=r['violations'],events=r['events'],traction_mm=float(x[:,34].max()),peak_deg=r['max_angle'],margin_tcp_mm=5.-1000.*float(z[j,2]),
  error_trz_mm=(1000*z[j,8:11]).tolist(),terminal_error_trz_mm=r['last_error_mm'],force_margin_N=6.-float(z[:,1].max()),
  peak_N=r['peak'],release_peak_N=float(rel.max()) if len(rel) else None,over_6_ms=2*int((f[:,1]>6).sum()),
  reported_steps=r['steps'],trace=r['trace'])
def inspect(groups):
 rows=[]
 for name,ref in groups:
  meta,p,a=load(ref)
  labels=['adaptive','fixed6','convD']
  prior=check(meta,p,a)
  v={'prior':prior}
  for tag in labels:
   m,r,b=load(name+':'+tag);assert m==meta
   v[tag]=check(m,r,b)
   v[tag]['comparison']=compare(a,b)
   if v[tag]['trigger'] is not None and prior['trigger'] is not None:v[tag]['physical_lead_ticks']=prior['trigger']-v[tag]['trigger']
  rows.append(dict(name=name,methods=v))
 summary={}
 for key in ['prior',*labels]:
  z=[a['methods'][key] for a in rows]
  summary[key]=dict(n=len(z),roots=len({v['root'] for v in z}),full=sum(v['E12'] for v in z),clean=sum(v['clean'] for v in z),
    early=sum(v['early'] for v in z),over6_ms=sum(v['over_6_ms'] for v in z),changed=sum(v.get('comparison',{}).get('changed',False) for v in z),
    gained=[a['name'] for a in rows if not a['methods']['prior']['E12'] and a['methods'][key]['E12']],
    lost=[a['name'] for a in rows if a['methods']['prior']['E12'] and not a['methods'][key]['E12']])
 return dict(summary=summary,rows=rows)
if __name__=='__main__':
 old=inspect([(f'timing{i:02}',f'pitch{i:02}:pitch') for i in range(3,9)])
 new=inspect([(k,k+':prior') for k in (f'relief{i}_{l}' for i in (57,61) for l in ('lo','mid','hi'))])
 print(json.dumps(dict(physical_steps_added=0,training_updates=0,old=old,new=new),allow_nan=False))
