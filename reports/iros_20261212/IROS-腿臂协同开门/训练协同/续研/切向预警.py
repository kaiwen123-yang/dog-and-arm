"""D002 post-hoc, past-only pull proxy. Run via SSH stdin under D002 env.sh. No integration or optimizer."""
from pathlib import Path
import hashlib,os,json
import numpy as np
from effort_dynamic import integrated
from effort_proxy import tcp_jacobian
from depth_pose import _level
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
V=Path(os.environ['V'])
def causal(p,prev,xy,sincos,begin):
 # Current encoder, preceding applied goal, calibrated station-relative estimate, template opening cursor.
 # The closed hinge is fixed at station-relative [0.9, -0.725] m on the pull side.
 k=np.arange(1,len(p));old=p[:-1];curr=p[1:]
 _,f,mis=integrated(old[:,16:22],old[:,39:45],old[:,49:52],curr[:,16:22],curr[:,39:45],curr[:,49:52],prev[:-1,16:22],prev[1:,16:22],k>begin)
 tcp,_,_=tcp_jacobian(curr[:,16:22]);tangent=[]
 for i in k:
  psi=np.pi/4-np.arctan2(*sincos[i]);co,si=np.cos(psi),np.sin(psi);up=-p[i,46:49];u=up/np.linalg.norm(up)
  B=np.array([[co,-si,0.],[si,co,0.],[0,0,1]])@_level(u)
  delta=np.linalg.solve(B.T[:2,:2],xy[i])
  radius=(B@tcp[i-1])[:2]-np.array([.9,-.725])-delta
  tangent.append(np.dot(B@f[i-1],[radius[1],-radius[0],0.])/np.linalg.norm(radius))
 t=np.array(tangent);recent=np.convolve(t,np.ones(5)/5,mode='full')[:len(t)]
 return np.c_[k,t,recent,np.cumsum(np.where(k>begin,recent,0.))*.02,np.linalg.norm(f,axis=1)]
def analyze():
 main=read(V/'verified.json');rows=[]
 for name in ('reg1','newpanel'):
  for r in main['panels'][name]['rows']:
   if not r['task'].startswith('pull') or r['job']['controller']!='K':continue
   d=V/name/r['key'];assert digest(d/'trace.npz')==r['trace']
   with np.load(d/'trace.npz') as a:
    h=a['sensor'].astype(float);c=a['control'];sig=a['signals']
   # Read only the simulated onboard ABI and prerecorded controller cursor, before accessing scores.
   out=causal(h[:,:52],h[:,52:75],c[:,8:10],c[:,10:12],r['sw'])
   usable=np.flatnonzero(np.isin(c[1:,3],[4,5])&(out[:,0]>r['sw']))
   last=r['steps'];m={}
   for threshold in [6,8,10,12,14]:
    flags=usable[out[usable,3]>=threshold];first=int(out[flags[0],0]) if len(flags) else None
    m[threshold]=None if first is None else dict(tick=first,lead_to_failure_s=None if r['full'] else (last-10*first)*.002,tangential_mm=round(sig[10*first,8]*1000,4))
   rows.append(dict(group=name,task=r['task'],condition=r['job']['load'],events=r['events'],cause=r['cause'],max_impulse_Ns=round(float(out[usable,3].max()),3),alarms=m))
 totals={}
 for k in [6,8,10,12,14]:
  totals[k]={}
  for c in ['TCP','net_force','pass']:
   g=[v for v in rows if c in (v['cause'] or ['pass'])]
   alarms=[v['alarms'][k] for v in g if v['alarms'][k] is not None]
   totals[k][c]=dict(n=len(g),warn=len(alarms),lead_s=[v['lead_to_failure_s'] for v in alarms])
 print(json.dumps(dict(scope='Known K pull development branches. Threshold sweep, no action, not a held-out result. Signed resistive force integrated while nominal opening/holding, 5-tick causal mean.',steps=0,updates=0,source=digest(V/'verified.json'),rows=rows,totals=totals),allow_nan=False))
if __name__=='__main__':analyze()
