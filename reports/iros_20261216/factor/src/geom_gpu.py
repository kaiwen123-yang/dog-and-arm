"""CUDA batched inverse kinematics on logged TCP poses. No dynamics, learning or commands."""
from pathlib import Path as P
import json,hashlib,itertools,time,math,os
import numpy as np
import torch
import baseline_geometry as g
from scipy.spatial.transform import Rotation
torch.set_num_threads(1)
assert torch.cuda.is_available()
torch.set_default_dtype(torch.float64)
torch.cuda.set_per_process_memory_fraction(.24)
D='cuda'
def arr(x):return torch.as_tensor(x,device=D,dtype=torch.float64)
def rz(x):
    c=x.cos();s=x.sin();o=x*0
    return torch.stack([c,-s,o,s,c,o,o,o,o+1],-1).reshape(x.shape+(3,3))
def mv(A,x):return (A@x.unsqueeze(-1)).squeeze(-1)
def fk(q):
    xyz=arr(g.base)
    R=torch.eye(3,device=D)
    rot=arr(g.static)@rz(q)
    offs=arr(g.offset);points=[];axes=[]
    for i in range(6):
        xyz=xyz+mv(R,offs[i]);R=R@rot[...,i,:,:]
        points.append(xyz.expand_as(q[...,:3]))
        axes.append(R[...,2])
    p=xyz+mv(R,arr(g.tip))
    z=torch.stack(axes,-2)
    J=torch.cat((torch.linalg.cross(z,p.unsqueeze(-2)-torch.stack(points,-2)),z),-1).transpose(-1,-2)
    return p,R,J
def ik(q,target,O):
    for i in range(10):
        p,R,J=fk(q)
        M=O@R.transpose(-1,-2)
        de=.5*torch.stack([M[...,2,1]-M[...,1,2],M[...,0,2]-M[...,2,0],M[...,1,0]-M[...,0,1]],-1)
        e=torch.cat([target-p,de],-1)
        dq=torch.linalg.solve_ex(J,e.unsqueeze(-1)).result.squeeze(-1)
        q=q+dq/torch.clamp(dq.abs().amax(-1,keepdim=True)/.18,min=1.)
    p,R,J=fk(q)
    err=torch.linalg.vector_norm(p-target,dim=-1)
    E=torch.linalg.matrix_norm(R-O)
    ok=(err<1e-5)&(E<1.4142e-4)&torch.isfinite(q).all(-1)
    m=torch.rad2deg(torch.minimum(q-arr(g.limits[0]),arr(g.limits[1])-q))
    return q,ok,m
def smooth(s):
    x=s.clip(0.,1.)
    return x**3*(10.+x*(-15.+6.*x))
def probe(name):
    root=P('../iros-high-20261215')
    f=root/'films'/(name+'.npz');r=json.loads((root/'receipts'/(name+'.json')).read_bytes())
    y=np.load(f,allow_pickle=False)['sample'];assert hashlib.sha256(y.tobytes()).hexdigest()==r['physical_sha']
    assert r['pass_strict']
    y=y[y[:,65]>0].astype(float)
    n=81
    y=y[np.round(np.linspace(0,len(y)-1,n)).astype(int)]
    q=arr(y[:,24:30]);p,A,J=fk(q)
    check=np.array([g.arm(v)[0] for v in q.cpu().numpy()])
    referr=abs(check-p.cpu().numpy()).max()
    assert referr<1e-10
    Q,ok,m=ik(q,p,A)
    assert ok.all() and float((Q-q).abs().max())<1e-7
    B=arr(Rotation.from_quat(y[:,[5,6,7,4]]).as_matrix());W=B@A
    xyz=arr(y[:,1:4])
    world=xyz+mv(B,p)
    yaw=torch.atan2(B[0,1,0],B[0,0,0])
    ext=arr(np.maximum.accumulate(np.clip((y[:,32]-y[0,32])/(y[-1,32]-y[0,32]),0.,1.)))[None,:]
    sign= -1 if 'pull60' in name else 1
    L=[0,20,35,45,60,75,90,105,120]
    actions=[(0,0,1.)]+list(itertools.product(L[1:],[-4,-2,0,2,4],[.8,1.,1.2]))
    x0=list(itertools.product([-24,-12,0,12,24],[-24,-12,0,12,24],[-3,-1.5,0,1.5,3]))
    records=[];mark=time.monotonic()
    for j in range(0,len(x0),8):
        env=arr([s+a for s in x0[j:j+8] for a in actions])
        dx,dy,alpha,length,turn,rate=env.split(1,1)
        u=smooth(ext**rate);angle=torch.deg2rad(alpha+turn*4*u*(1-u))
        heading=yaw+.5*(angle[:,1:]+angle[:,:-1])
        ds=sign*length*torch.diff(u,dim=1)/1000
        def integrate(dist,beg):return torch.cat([dist[:,:1]*0,dist.cumsum(1)],1)+beg
        bx=integrate(ds*heading.cos(),xyz[0,0]+dx/1000)
        by=integrate(ds*heading.sin(),xyz[0,1]+dy/1000)
        base=torch.stack([bx,by,xyz[:,2].expand_as(bx)],-1)
        U=rz(angle)@B
        F=U.transpose(-1,-2)
        Q,ok,m=ik(q.expand(len(env),-1,-1),mv(F,world-base),F@W)
        emin=m.amin((-1,-2))
        jump=torch.rad2deg(torch.diff(Q,dim=1).abs().amax((-1,-2)))
        allok=ok.all(1)
        records.append(torch.stack([allok.double(),emin,jump,ok.sum(1).double()],1).cpu().numpy())
        if j%32==0:print(name,j,round(time.monotonic()-mark,1),flush=True)
    z=np.concatenate(records).reshape(len(x0),len(actions),4)
    good=(z[:,:,0]==1)&(z[:,:,1]>=0)&(z[:,:,2]<15)
    margins=np.where(good,z[:,:,1],-np.inf)
    static=good[:,0]
    rows=[]
    for k,(d,a,b) in enumerate(actions):
        valid=good[:,k]
        rows.append(dict(length_mm=sign*d,turn_deg=a,exponent=b,path_valid=int(valid.sum()),
          rescue=int((valid&~static).sum()),loss=int((~valid&static).sum()),
          angle_margin_p50_deg=float(np.median(margins[valid,k])) if valid.any() else None))
    best=margins.argmax(1)
    evidence=[]
    for i,origin in enumerate(x0):
        evidence.append([*origin,int(static[i]),int(good[i].any()),int(best[i]) if good[i].any() else None,
            round(float(margins[i,best[i]]),5) if good[i].any() else None])
    return dict(id=name,physical_sha=r['physical_sha'],fk_max_error_m=float(referr),samples=n,initial_boxes=len(x0),actions=len(actions),
       paths=len(actions)*len(x0),poses=int(z.shape[0]*z.shape[1]*n),converged_poses=int(z[:,:,3].sum()),
       park=int(static.sum()),best_fixed=max(rows,key=lambda v:v['path_valid']),any_path=int(good.any(1).sum()),
       low_margin_park=int((static&(margins[:,0]<3.)).sum()),park_3deg=int((margins[:,0]>=3.).sum()),
       any_3deg=int((margins.max(1)>=3.).sum()),rows=rows,
       per_origin_columns=['dx_world_mm','dy_world_mm','yaw_offset_deg','park','any','best_index','margin_deg'],per_origin=evidence)
with torch.no_grad():
    studies=[probe(k) for k in ['check40-push25-40-nominal-quiet-p6','check40-pull60-40-nominal-quiet-p6',
          'check40-pull60-93-both-quiet-p6','coordinated-pull60-510-both-quiet-p6']]
    out=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,max_gpu_bytes=torch.cuda.max_memory_allocated(),studies=studies)
    dst=P('delivery/geometry_gpu.json')
    tmp=dst.with_suffix('.part');tmp.write_text(json.dumps(out,indent=1,allow_nan=False));tmp.replace(dst)
    print([(x['id'],x['park'],x['any_path'],x['best_fixed']) for x in studies])
