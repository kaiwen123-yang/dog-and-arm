"""Read D002/D003 trace data in the frozen D003 stage environment.
Print descriptive diagnostics only. No simulator, model update or dispatch.
Usage after sourcing stage_env.sh: python -B phase_audit.py > phase.json
"""
import numpy as np, json, hashlib, pathlib, collections
import e_audit as e
from effort_proxy import tcp_jacobian, SCALE, OFF
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def one(d):
    r=e.read(d/'result.json')
    assert r['trace']==digest(d/'trace.npz') and r['plan']==digest(d.parent/'plan.json')
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        x=f['control'].astype(float);h=f['sensor'].astype(float);s=f['signals'].astype(float);u=f['applied']
    assert len(s)==r['steps'] and np.array_equal(h[1:,68:75],u[:-1,2:])
    start,z=e.probe(h,x,r['task'][:-2])
    assert start==r['sw'] and int(z[0,0])==start+1 and np.all(np.diff(z[:,0])==1)
    k0=10*start
    loaded=s[(s[:,0]==4)|(s[:,0]==5)]
    assert np.max(abs(np.linalg.norm(loaded[:,8:11],axis=1)-loaded[:,2]))<1e-7
    out=dict(panel=d.parent.name,case=d.name,root=r['root'],task=r['task'],load=r['job']['load'],events=r['events'],trace=r['trace'],started_s=.02*start,full=r['full'],n=len(z),
             end_s=(len(s)-k0)*.002,credited_steps=r['steps'],loaded_n=len(loaded),
             early=r['entry']['early'],peak_loaded_N=max(loaded[:,1]),max_error_mm=1000*max(loaded[:,2]),
             end_signed_mm=loaded[-1,8]*1000,initial_signed_mm=loaded[0,8]*1000,
             min_signed_mm=1000*min(loaded[:,8]),max_signed_mm=1000*max(loaded[:,8]),
             largest_nontangent_mm=1000*max(np.linalg.norm(loaded[:,9:11],axis=1)),samples={})
    for t in [10,20,30,35,40,45,50,60,75,100,125,150,175,200,225,250,275,300,325]:
        if t>len(z):break
        a=start+t
        # Crop BEFORE the current action. Validate the physical observable against prefix-only recomputation.
        if t in (40,45,50,125,200):
            _,pref=e.probe(h,x,r['task'][:-2],a+1)
            assert np.allclose(pref,z[:t],rtol=1e-10,atol=1e-11)
        q=h[a,16:22];old=OFF+SCALE*h[a,68:74]
        lag=1000*np.linalg.norm(tcp_jacobian(old)[0]-tcp_jacobian(q)[0])
        past=(z[t-1,1]-z[t-6,1])/.1
        score=s[10*a-1]
        out['samples'][str(t)]=[past,lag,score[8]*1000,score[2]*1000,score[3],score[1],z[t-1,1]]
    return out
def calc():
    rows=[]
    for p in (e.V/'reg1',e.V/'newpanel',e.W/'recovery'):
        for d in sorted(p.glob('dev-*')):
            if d.name.endswith(('_K','_recover')):rows.append(one(d))
    assert len(rows)==48 and len({v['root'] for v in rows})==16
    assert len({v['trace'] for v in rows})==48
    return dict(columns=['proxy_N_prev100ms','target_lag_norm_mm','signed_tangent_mm','tcp_mm','angle_deg','force_N','impulse_Ns'],
      units='Samples keyed by ticks since template opening at 50 Hz. Only columns 0,1,6 are pre-action diagnostics. Columns 2..5 are prior simulator substep, scoring only. Repeated within root. No control authority.',
      source_sha256=digest(pathlib.Path(e.__file__)),rows=rows)
if __name__=='__main__':print(json.dumps(calc(),allow_nan=False))
