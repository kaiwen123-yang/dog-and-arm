"""D006. Causal estimate of relative displacement change on archived pull trajectories.
Source the D006 environment and run python -B axial.py. No dynamics or dispatch.
"""
import json, numpy as np, mujoco as mj
from native5_check import load
from tx_model import Sense
from effort_proxy import tcp_jacobian
from scipy.spatial.transform import Rotation
M=mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/pull.mjb')
D=mj.MjData(M)
TCP=M.site('p4_grasp').id
GRIP=M.site('door_single_front_handle').id
H=('analytic','body5','body9','tx5','tx9')
sensors={key:Sense(key,'mean') for key in H}

def features(sensor,control,i,j):
    # At tick k use only [k-1,k) and joint orientation at k-1.
    s=sensor[:j+1]
    z=tcp_jacobian(s[i:j,16:22])[2][:,:,-1]
    enabled=np.r_[False,np.maximum.accumulate(control[:j,3]>=4)]
    assert np.all(enabled[i+1:]) and not enabled[i]
    u={} 
    for key,net in sensors.items():
        force=net.batch(s[:,:52],s[:,52:75],enabled)[i+1:j+1]
        u[key]=np.cumsum((force*z).sum(1))*.02
    u['time']=np.arange(1,j-i+1)*.02
    return z,u

def reference(a,i,j,z):
    # Judge data only for validation and offline target after all features are built.
    t=[]
    for k,q in enumerate(a['qpos'][i:j+1]):
        D.qpos[:]=q
        mj.mj_kinematics(M,D)
        axis=D.site_xmat[TCP].reshape(3,3)[:,2]
        rot=Rotation.from_quat(np.roll(q[3:7],-1)).as_matrix()
        if k<j-i:assert np.max(abs(rot@z[k]-axis))<2e-5
        t.append(float(1e3*(D.site_xpos[TCP]-D.site_xpos[GRIP])@axis))
    return np.asarray(t)

def series(key):
    meta,r,a=load(key)
    c=a['control']
    i=int(np.flatnonzero(c[:,3]==4)[0])
    assert i==r['sw']
    j=int(np.flatnonzero(c[:,3]>=6)[0]) if (c[:,3]>=6).any() else len(c)-1
    assert j>i and meta['task'].startswith('pull')
    z,u=features(a['sensor'],c,i,j)
    t=reference(a,i,j,z)
    y=t[1:]-t[0]
    s=a['signals']
    d=dict(key=key,sha=r['trace'],root=r['root'],load=r['load'],full=r['full'],task=meta['task'],
      history=[i,j],z0=float(t[0]),zlast=float(t[-1]),delta=float(y[-1]),physical_start=bool(r['from_zero']),
      first_tan_mm=float(s[i*10,8]*1000),last_tan_mm=float(s[min(j*10+9,len(s)-1),8]*1000),
      ik_rejects=r['ikfail'],max_angle=r['max_angle'],peak_N=r['loaded_peak'],tcp_mm=r['max_tcp_mm'],
      measured_change_mm=float(y[-1]),impulses={k:float(q[-1])for k,q in u.items()})
    return d,u,y

def calibrate(a):
    # Equal trajectory weight, single least squares coefficient, no intercept.
    return {k:sum(float((u[k]*y).mean())for _,u,y in a)/sum(float((u[k]**2).mean()) for _,u,y in a)
      for k in a[0][1]}
def score(a,w):
    rows=[]
    for row,u,y in a:
        err={k:u[k]*v-y for k,v in w.items()}
        summary={k:dict(last_mm=float(e[-1]),mean_abs_mm=float(abs(e).mean()),max_abs_mm=float(abs(e).max())) for k,e in err.items()}
        row['residual']=summary
        if not row['physical_start']:
            ix=np.unique(np.r_[np.arange(0,len(y),5),len(y)-1])
            row['curve']={'ticks':(ix+1).tolist(),'true_mm':y[ix].tolist(),**{k:(u[k][ix]*v).tolist()for k,v in w.items()}}
        rows.append(row)
    def metric(k,group):
        val=[r['residual'][k] for r in group]
        return dict(trajectory_MAE=float(np.mean([r['mean_abs_mm']for r in val])),
           terminal_MAE=float(np.mean([abs(r['last_mm'])for r in val])),
           worst_point=float(max(r['max_abs_mm']for r in val)))
    return dict(n=len(rows),roots=len({r['root']for r in rows}),metrics={k:metric(k,rows)for k in w},
      by_load={l:{k:metric(k,[r for r in rows if r['load']==l]) for k in w}for l in sorted({r['load'] for r in rows})},rows=rows)

if __name__=='__main__':
    cal=[series(f'team{i:02}:team')for i in (0,1,2,9,10,11)]+[series(f'frozen{i:02}:forward')for i in range(3,9)]
    check=[series(f'{p}{i:02}_{l}:{tag}')for p,tag,indices in [('stage','team',(8,9,12,13)),('phase','refined',(16,17,20,21))]
        for i in indices for l in ('lo','mid','hi')]
    assert not {x[0]['root']for x in cal}&{x[0]['root']for x in check}
    long=[series(f'long{i:02}_limited:limited')for i in (3,6)]
    w=calibrate(cal)
    print(json.dumps(dict(coeff=w,transfer=score(check,w),long=score(long,w),calibration=score(cal,w),physics_steps=0,updates=0),allow_nan=False))
