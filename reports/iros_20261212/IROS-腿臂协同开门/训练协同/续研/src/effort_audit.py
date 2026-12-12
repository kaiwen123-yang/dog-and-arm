"""Read-only D001 GEO1/GEO2 and four MM09 train motion audits. No replay or dynamics.
Run with effort modules and frozen depth_pose.py on the import path, bytecode disabled.
"""
from pathlib import Path
from hashlib import sha256
import json
from scipy.spatial.transform import Rotation
import numpy as np
from effort_proxy import tcp_jacobian,force_fit,residual
from effort_dynamic import integrated,EffortObserver

D001=Path('/root/autodl-tmp/iros-train-20261212-01a26974')


def case(folder,is_old=False):
    r=json.loads((folder/'result.json').read_text())
    if is_old:
        assert r['split']=='train' and r['mode']=='clean' and not r['origin_tick']
        path=folder/'motion.npz'
        digest=r['files']['motion.npz']
    else:
        path=folder/'trace.npz'
        digest=r['trace']
    assert sha256(path.read_bytes()).hexdigest()==digest
    with np.load(path,allow_pickle=False) as f:
        # The model gets only encoder, gyro and previously applied commands.
        qp=f['qpos'];ve=f['qvel'];ap=f['commands' if is_old else 'applied']
        assert len(qp)==len(ve)==len(ap)+1
        n=len(ap)
        q=qp[:,23:29].astype('f').astype(float)
        v=ve[:,22:28].astype('f').astype(float)
        gyro=ve[:,3:6].astype('f').astype(float)
        jaw=(qp[:,29]-qp[:,30]).astype('f').astype(float)
        jv=(ve[:,28]-ve[:,29]).astype('f').astype(float)
        cmd=ap[:,2:8].astype('f').astype(float)
        sw=None if is_old else r['sw']
        interp=(np.arange(n)>=sw if sw is not None else np.zeros(n,dtype=bool))
        _,jac,_=tcp_jacobian(q[1:])
        instant,_=force_fit(jac,residual(q[1:],v[1:],cmd))
        tau,force,mis=integrated(q[:-1],v[:-1],gyro[:-1],q[1:],v[1:],gyro[1:],
                                 np.vstack((np.zeros(6),cmd[:-1])),cmd,interp)
        # Check the one-step interface against independent batched alignment.
        def pair(k):
            p=np.zeros(52);p[16:22]=q[k];p[39:45]=v[k];p[49:]=gyro[k]
            p[22]=jaw[k];p[45]=jv[k]
            a=np.zeros(23)
            if k:
                a[16:23]=ap[k-1,2:9]
            return p,a
        checks=[1,n//2,n-1]
        if sw is not None:
            checks.extend([sw-1,sw,sw+1])
        for k in checks:
            if not 0<k<n:
                continue
            obs=EffortObserver()
            assert obs.step(*pair(k)) is None
            z=obs.step(*pair(k+1),interp[k])
            for value,expected in [(z['force'],force[k]),(z['tau'],tau[k]),(z['mismatch'],mis[k])]:
                np.testing.assert_allclose(value,expected,rtol=1e-8,atol=1e-9)
        # Scoring begins here. Partial terminal intervals cannot feed a later command.
        b=f['force' if is_old else 'signals']
    size=len(b)//10
    assert size in (n-1,n)
    b=b[:size*10].reshape(size,10,-1)
    phase=b[:,-1,0]
    scalar=b[:,:,3 if is_old else 1]
    mean=scalar.mean(1);last=scalar[:,-1]
    static=np.linalg.norm(instant[:size],axis=1)
    dynamic=np.linalg.norm(force[:size],axis=1)
    out=dict(source=digest,task=r['task'],intervals=size,partial=int(n-size),
             online_checks=len(checks),by_phase={})
    for k in (2,3,4,5,6):
        mask=phase==k
        if not mask.any():
            continue
        out['by_phase'][k]=dict(n=int(mask.sum()),mean_force_N=qstats(mean[mask]),
            last_abs_N=qstats(abs(last-static)[mask]),avg_abs_N=qstats(abs(mean-dynamic)[mask]),
            avg_mismatch_Nm=qstats(mis[:size][mask]))
    # Signed torque is only a reconstructed consistency check, not a measured force vector.
    if not is_old:
        ang=qp[1:size+1,-1]
        rot=Rotation.from_quat(np.roll(qp[1:size+1,3:7],-1,axis=1))
        fw=rot.apply(force[:size])
        dx=-.095 if r['task'].startswith('pull') else .095
        dr=np.stack([-dx*np.sin(ang)-.724*np.cos(ang),dx*np.cos(ang)-.724*np.sin(ang),
                     np.zeros_like(ang)],axis=1)
        torque=-(fw*dr).sum(1)
        omega=ve[:size+1,-1]
        reference=(.7072+12*.424**2)*np.diff(omega)*50+.3*omega[1:]+.1
        mask=(phase==4)&(omega[1:]>.02)&(omega[:-1]>.02)
        for width in [1,5]:
            def smooth(a):
                return np.convolve(a,np.ones(width)/width,mode='full')[:len(a)]
            use=smooth(mask)>.999
            if use.any():
                est=smooth(torque)[use];target=smooth(reference)[use]
                out[f'axis_score_{width}']=dict(n=int(use.sum()),negative=int((est<0).sum()),
                    approx_abs_Nm=qstats(abs(est-target)))
    return out


def qstats(x):
    return np.quantile(x,[.5,.95,1]).round(6).tolist()


def main():
    out={}
    for name in ('geo1','geo2'):
        for path in sorted((D001/name).glob('dev-*/result.json')):
            out[name+'/'+path.parent.name]=case(path.parent)
    for i in range(4):
        key=f'clean-{i:04}'
        out['MM09-train/'+key]=case(D001.parent/'mm09-20261210/jobs'/key,True)
    assert len(out)==24
    print(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    main()
