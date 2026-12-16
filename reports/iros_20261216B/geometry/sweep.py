"""GPU geometry audit of frozen observations. No simulator or optimizer imports.
Run from the separate analysis root next to iros-factor-20261216. See README.md.
"""
from pathlib import Path as P
import csv
import math
from hashlib import sha256
import json
import os
import subprocess
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from selector import T, RATE, CORRECTION, RAD, action_set, conflict, rank_local

ROOT=P('../iros-factor-20261216').resolve()
sys.path.append(str(ROOT/'src'))
sys.argv=['sweep.py',str(ROOT/'shadow')]
import baseline_geometry as g

def sha(b):
    return sha256(b).hexdigest()

def nv():
    return subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]

def check_device():
    usage=nv()
    free,used,util=map(int,usage.split(','))
    if free<24000 or used>2048 or util>20:
        raise RuntimeError('device busy '+usage)
    if len(os.sched_getaffinity(0))!=1:
        raise RuntimeError('pin to one CPU')
    return usage

def device():
    before=check_device()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    return dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),before=before,
                threads=1,cpu=list(os.sched_getaffinity(0)),allocator_limit_GiB=8)

def arr(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float64)

def rz(a):
    c,s,o=a.cos(),a.sin(),a*0
    return torch.stack([c,-s,o,s,c,o,o,o,o+1],-1).reshape(*a.shape,3,3)

def ry(a):
    c,s,o=a.cos(),a.sin(),a*0
    return torch.stack([c,o,s,o,o+1,o,-s,o,c],-1).reshape(*a.shape,3,3)

def mv(A,x):
    return (A@x.unsqueeze(-1)).squeeze(-1)

def fk(q):
    # Matches geom_gpu.py joint convention, local to the base.
    xyz=BASE
    R=EYE
    rot=STATIC@rz(q)
    points=[]
    axes=[]
    for i in range(6):
        xyz=xyz+mv(R,OFF[i])
        R=R@rot[...,i,:,:]
        points.append(xyz.expand_as(q[...,:3]))
        axes.append(R[...,2])
    p=xyz+mv(R,TIP)
    z=torch.stack(axes,-2)
    J=torch.cat((torch.linalg.cross(z,p.unsqueeze(-2)-torch.stack(points,-2)),z),-1).transpose(-1,-2)
    return p,R,J

def ik(q,target,O):
    for _ in range(6):
        p,R,J=fk(q)
        M=O@R.transpose(-1,-2)
        w=.5*torch.stack([M[...,2,1]-M[...,1,2],M[...,0,2]-M[...,2,0],M[...,1,0]-M[...,0,1]],-1)
        dq=torch.linalg.solve_ex(J,torch.cat([target-p,w],-1).unsqueeze(-1)).result.squeeze(-1)
        q=q+dq/torch.clamp(dq.abs().amax(-1,keepdim=True)/.18,min=1.)
    p,R,J=fk(q)
    err=torch.linalg.vector_norm(p-target,dim=-1)
    E=torch.linalg.matrix_norm(R-O)
    ok=(err<1.e-6)&(E<1.4142e-5)&torch.isfinite(q).all(-1)
    return q,ok

def ids():
    for prefix,m in [('load',8),('transfer',4)]:
        for i in range(1,m+1):
            path=ROOT/'delivery'/f'{prefix}{i:02d}.plan.json'
            spec=json.loads(path.read_bytes())
            for case in spec['jobs']:
                key='-'.join([case['group'],case['task'],str(case['env']['slot']),case['dr'],case['profile'],case['law']])
                yield key,prefix,spec['build'],case

def evidence():
    observations=[]
    sources=[]
    poses=[]
    for k,study,version,case in ids():
        receipt=ROOT/'receipts'/(k+'.json')
        r=json.loads(receipt.read_bytes())
        assert r['id']==k and r['build']==version and r['case']==case
        with np.load(ROOT/'films'/(k+'.npz'),allow_pickle=False) as data:
            film=data['sample']
        assert sha(film.tobytes())==r['physical_sha']
        y=film[film[:,65]>0].astype(float)
        task=r['task']
        slot=r['env']
        end={'push15':15,'push25':25,'pull60':60}[task]
        angles=np.degrees(y[:,32])
        sources.append(dict(id=k,study=study,film_sha256=r['physical_sha'],receipt_sha256=sha(receipt.read_bytes()),
                            build=version,open_steps=r['open_steps'],full=r['pass_strict']))
        # First crossing only. Do not look at downstream measurements when computing rankings.
        for angle in [2,6,10,12,14,18,20,24,27,30,33,35,38,40,45,50,54,56,58]:
            if angle>=end:
                break
            hits=np.flatnonzero(angles>=angle)
            if not len(hits):
                continue
            j=int(hits[0])
            assert abs(angles[j]-angle)<.3
            y1=angles[j+25]-angles[j] if j+25<len(y) else None
            obs=dict(id=k,study=study,task=task,slot=slot,group=r['group'],profile=r['profile'],
                angle=angle,t=round((y[j,0]-r['opening'])*.002,3),angle_actual=angles[j],next_500ms_gain_deg=y1,
                full=r['pass_strict'],failure=r['failure'],sample_step=int(y[j,0]))
            observations.append(obs)
            poses.append(y[j])
    assert len(sources)==672 and len(set(r['id'] for r in sources))==672
    return sources,observations,np.stack(poses)

def block(rows,y,factor):
    # Local target rate chosen independently of the observed future or outcome.
    N=len(rows)
    push=np.array([r['task']!='pull60' for r in rows])
    actions=arr(np.stack([action_set(v)[1] for v in push]))
    q=arr(y[:,24:30])
    theta=arr(y[:,32])
    B=arr(Rotation.from_quat(y[:,[5,6,7,4]]).as_matrix())
    yaw=torch.atan2(B[:,1,0],B[:,0,0])
    f=torch.stack([yaw.cos(),yaw.sin(),yaw*0],-1)
    p,R,J=fk(q)
    world=mv(B,p)
    W=B@R
    tool_z=W[:,:,2]
    Jworld=torch.cat([B@J[:,:3],B@J[:,3:]],1)
    cond=torch.linalg.cond(Jworld)
    radius=np.hypot(.095,.724)
    hx=arr(np.where(push,.095,-.095))
    hvec=mv(rz(theta),torch.stack([hx,hx*0+.724,hx*0],-1))
    t=torch.stack([-hvec[:,1],hvec[:,0],theta*0],-1)/radius
    proj=(t*f).sum(-1)*arr(np.where(push,1.,-1.))
    rho=(t*tool_z).sum(-1)
    speed=arr(np.where(push,1.8,1.8*factor))*RAD
    # At the final sampled degree, do not request travel beyond the task.
    goals=arr([int(r['task'][4:]) for r in rows])*RAD
    speed=torch.minimum(speed,(goals-theta)/T)
    wz=speed*arr(np.where(push,.5,-1/6))
    vertical=arr([0.,0.,1.])
    heading=actions[:,:,0,None]*f[:,None,:]+actions[:,:,1,None]*vertical
    omega=actions[:,:,2,None]*B[:,None,:,1]+actions[:,:,3,None]*vertical
    translation=heading+torch.linalg.cross(omega,world[:,None,:])
    nominal=torch.cat([(radius*speed[:,None]*t)[:,None]-translation,
                       (wz[:,None]*vertical)[:,None]-omega],-1)
    bias=torch.cat([tool_z*CORRECTION,tool_z*0],1)
    solution=torch.linalg.solve_ex(Jworld,torch.cat([nominal,bias[:,None,:]],1).transpose(1,2)).result.transpose(1,2)
    center=solution[:,:-1,:]
    spread=solution[:,-1:,:].abs()
    pred=(center.abs()+spread).amax(-1)
    qcenter=q[:,None,:]+T*center
    margin=torch.minimum(qcenter-LOW,HIGH-qcenter).amin(-1)
    spare=torch.minimum(qcenter-LOW,HIGH-qcenter)-T*spread
    min_spare=spare.amin(-1)
    # Freeze future body and tool motion hypotheses, solve nonlinear IK independently.
    start=q[:,None,None,:]
    prev=start
    feasibility=[]
    needs=[]
    margin_exact=[]
    for dt in [T/2,T]:
        dyaw=dt*actions[:,:,3]
        # Body center follows a differential-drive arc. There is no lateral command.
        psi=yaw[:,None]+dyaw/2
        distance=dt*actions[:,:,0]*torch.sinc(dyaw/(2*math.pi))
        delta=torch.stack([distance*psi.cos(),distance*psi.sin(),dt*actions[:,:,1]],-1)
        B1=rz(dyaw)@B[:,None,:,:]@ry(dt*actions[:,:,2])
        O1=rz(dt*wz)@W
        wh=world+mv(rz(dt*speed),hvec)-hvec
        desired=wh[:,None,:]+(dt*CORRECTION*arr([-1.,0.,1.]))[None,:,None]*tool_z[:,None,:]
        Binv=B1.transpose(-1,-2)
        X=mv(Binv[:,:,None,:,:],desired[:,None,:,:]-delta[:,:,None,:])
        A=(Binv@O1[:,None])[:,:,None,:,:]
        q1,ok=ik(prev.expand(*X.shape[:-1],6),X,A)
        feasibility.append(ok.all(-1))
        needs.append((q1-prev).abs().amax((-2,-1))/(T/2))
        margin_exact.append(torch.minimum(q1-LOW,HIGH-q1).amin((-2,-1)))
        prev=q1
    good=feasibility[0]&feasibility[1]
    req=torch.maximum(*needs)
    mmin=torch.minimum(*margin_exact)
    remaining=torch.minimum(q-LOW,HIGH-q).amin(-1)
    # Check on a separate CPU implementation with no dependence on future samples.
    for i in [0,N-1]:
        scores=rank_local(q[i].cpu(),g.limits[0],g.limits[1],Jworld[i].cpu(),B[i].cpu(),
                          world[i].cpu(),tool_z[i].cpu(),t[i].cpu(),radius,speed[i].item(),
                          np.array([0.,0.,wz[i].item()]),actions[i].cpu())
        assert np.max(abs(scores['required']-pred[i].cpu().numpy()))<1e-8
        assert np.max(abs(scores['margin']-margin[i].cpu().numpy()))<1e-8
        assert np.max(abs(g.arm(q[i].cpu().numpy())[0]-p[i].cpu().numpy()))<1e-10
    assert bool(torch.isfinite(pred).all() and torch.isfinite(req).all())
    return [x.cpu().numpy() for x in
            [pred,margin,min_spare,req,mmin,good,remaining,proj,rho,cond,speed]]

def write_csv(path,rows):
    with P(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    tic=time.monotonic()
    assert P.cwd().name=='iros-envelope-20261216' and __debug__
    sources,rows,y=evidence()
    print('observations',len(rows),'trajectories',len(sources),flush=True)
    meta=device()
    BASE,OFF,STATIC,TIP,LOW,HIGH=map(arr,[g.base,g.offset,g.static,g.tip,*g.limits])
    EYE=torch.eye(3,device='cuda')
    with torch.inference_mode():
        for factor in [1,2]:
            parts=[]
            for i in range(0,len(rows),768):
                parts.append(block(rows[i:i+768],y[i:i+768],factor))
                if i%3072==0:print('factor',factor,'pose',i,flush=True)
            stack=[np.concatenate(v) for v in zip(*parts)]
            np.savez_compressed('result'+str(factor)+'.npz',**dict(zip(
                ['pred','margin','spare','req','mmin','good','initial','proj','rho','cond','speed'],stack)))
            print('residual checks',factor,int(stack[5].sum()),stack[5].size,flush=True)
    write_csv('sources.csv',sources)
    write_csv('poses.csv',rows)
    meta.update(max_reserved=torch.cuda.max_memory_reserved(),elapsed=round(time.monotonic()-tic,2),
                poses=len(rows),runs=len(sources),actions=action_set(True)[0],files={})
    for f in [P('selector.py'),P('sweep.py'),ROOT/'src/baseline_geometry.py',ROOT/'src/geom_gpu.py',
              ROOT/'shadow/sim/scenes/assembly_preview.xml',P('sources.csv'),P('poses.csv'),
              P('result1.npz'),P('result2.npz')]:
        meta['files'][str(f)]=sha(f.read_bytes())
    P('run.json').write_text(json.dumps(meta,indent=1))
    print(meta,flush=True)
