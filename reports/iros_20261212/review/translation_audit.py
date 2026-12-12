"""Offline base-translation diagnostic. Never connects to a robot, issues commands or advances physics.
Run after stage_env.sh with the frozen D002/D003 case directories and E0 odometry coefficients.
"""
import json,numpy as np,os,hashlib
from pathlib import Path
from scipy.spatial.transform import Rotation
from effort_dynamic import integrated,_JOINTS,_FIXED,_COM,_MASS,tcp_jacobian,force_fit
from scripts.mm10.learning10 import coefs
V,W=map(lambda k:Path(os.environ[k]),('V','W'))
coef=coefs()
def mag(a):return np.linalg.norm(a,axis=-1)
def matrix(q):
    # H = sum_i m_i J_i^T, shape [sample,6,3]. Translations in the robot frame.
    n=len(q)
    t=np.zeros((n,3));R=np.broadcast_to(np.eye(3),(n,3,3))
    p=[];axes=[];H=np.zeros((n,6,3))
    for i,(d,A) in enumerate(zip(_JOINTS,_FIXED)):
        t=t+R@d;p.append(t)
        R=R@A;axes.append(R[...,2])
        R=R@Rotation.from_euler('z',q[:,i:i+1]).as_matrix()
        c=t+R@_COM[i]
        H[:,:i+1,:]+=_MASS[i]*np.cross(np.stack(axes,axis=1),c[:,None,:]-np.stack(p,axis=1))
    return H
def accel(s):
    speed=s[:,35:39]@coef
    mid=(speed[1:]+speed[:-1])/2
    w=(s[1:,49:52]+s[:-1,49:52])/2
    x=np.column_stack([mid,mid*0,mid*0])
    # Forward change only or plus omega cross velocity (both causal).
    b=np.column_stack([np.diff(speed)*50,mid*0,mid*0])
    return b,b+np.cross(w,x)
def check_jacobian():
    # Independent central differences of the first mass moment by serial FK.
    def moment(q):
        t=np.zeros(3);R=np.eye(3);total=np.zeros(3)
        for qi,d,A,m,c in zip(q,_JOINTS,_FIXED,_MASS,_COM):
            t=t+R@d;R=R@A@Rotation.from_rotvec([0.,0.,qi]).as_matrix()
            total+=m*(t+R@c)
        return total
    poses=np.random.default_rng(700).uniform(-1.,1.,(12,6))
    finite=np.array([[(moment(q+v)-moment(q-v))/2e-6 for v in np.eye(6)*1e-6] for q in poses])
    err=float(np.max(np.abs(matrix(poses)-finite)))
    assert err<1.e-7
    return err
def C(delta,H):return (H@delta[...,None])[...,0]
def base(s,sw):
    a=s[:-1];b=s[1:]
    tau,orig,_=integrated(a[:,16:22],a[:,39:45],a[:,49:52],b[:,16:22],b[:,39:45],b[:,49:52],a[:,68:74],b[:,68:74],np.arange(1,len(s))>sw)
    mid=.5*(a[:,16:22]+b[:,16:22])
    H=matrix(mid);J=tcp_jacobian(mid)[1]
    fore,turn=accel(s)
    def fit(delta):return force_fit(J,tau+C(delta,H))[0]
    return {'base':orig,'encoder_x':fit(fore),'encoder_turn':fit(turn)},fit
def one(d):
    r=json.loads((d/'result.json').read_bytes())
    assert hashlib.sha256((d/'trace.npz').read_bytes()).hexdigest()==r['trace']
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        s=f['sensor'].astype(float);q=f['qpos'];v=f['qvel'];g=f['signals'];u=f['applied']
    assert np.array_equal(s[1:,68:75],u[:-1,2:])
    n=len(s);idx=np.arange(1,n)
    estimates,fit=base(s,r['sw'])
    for end in (83,r['sw']+35):
        z,_=base(s[:end],r['sw'])
        assert all(np.allclose(estimates[k][:end-1],a,atol=1e-8) for k,a in z.items())
    # Oracle only, the two estimates above do not read actual motion.
    R=Rotation.from_quat(np.roll(q[:-2,3:7],-1,axis=1)).as_matrix().transpose(0,2,1)
    ac=(R@np.diff(v[:n,:3],axis=0)[...,None])[...,0]*50
    estimates['oracle_x']=fit(ac*np.array([1,0,0]))
    estimates['oracle_xyz']=fit(ac)
    estimates['oracle_neg']=fit(-ac)
    f=g[:(n-1)*10].reshape(-1,10,26)
    truth=(R@f[:,:,14:17].mean(1)[...,None])[...,0]
    def past8(z):return np.convolve(z.astype(int),np.ones(8,dtype=int),'full')[:len(z)]==8
    mask=past8((np.isin(f[:,:,0],[0,1]) & (f[:,:,1]<1e-7)).all(1))&(idx<r['sw'])
    active=mag(v[idx,:2])
    groups={'open_hold':past8(np.isin(f[:,:,0],[4,5]).all(1))&(idx>=r['sw']+8)}
    if d.name.endswith(('_lo_K','_clean_recover')):
        groups['moving']=mask&(active>.05)
        groups['stationary']=mask&(active<.005)
    return dict(name=d.name,panel=d.parent.name,root=r['root'],task=r['task'],load=r['job']['load'],trace=r['trace']),{name:{k:mag(z[m]-truth[m]) for k,z in estimates.items()} for name,m in groups.items()}
def stat(y):
    return dict(n=len(y),mean=float(y.mean()),p95=float(np.percentile(y,95)),max=float(y.max()),over05=int((y>.5).sum()),over1=int((y>1.).sum()))
cases=[one(d) for parent in (V/'reg1',V/'newpanel',W/'recovery') for d in sorted(parent.glob('dev-*')) if d.name.endswith(('_K','_recover'))]
def group(tag,selector=lambda m:True):
    z=[x[tag] for m,x in cases if selector(m) and tag in x]
    return {k:dict(**stat(np.concatenate([v[k] for v in z])),better_per_trace=int(sum(v[k].mean()<v['base'].mean() for v in z)),trajectories=len(z)) for k in z[0]}
out={tag:group(tag) for tag in ('moving','stationary','open_hold')}
out['high_pull']=group('open_hold',lambda m:m['task'].startswith('pull') and m['load']=='hi')
assert out['moving']['base']['over05']==146 and out['stationary']['base']['over05']==0
assert abs(out['open_hold']['base']['mean']-.1518456576187696)<1e-6
out['per_trace']=[dict(**m,metrics={name:{k:stat(v) for k,v in z.items()} for name,z in res.items()}) for m,res in cases]
out['finite_difference_max_abs']=check_jacobian()
print(json.dumps(out,allow_nan=False))
