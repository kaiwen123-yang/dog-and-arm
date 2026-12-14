"""D54, D006 src/env.sh. Sensor reconstruction and offline kinematic scoring only.
No rollout, command changes or learning. 'sw' is the nominal reference transition.
"""
import json,os,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from geo_rz import estimate_base
from effort_proxy import tcp_jacobian

G=Path(os.environ['G'])
pivot=np.array([1.5,-.425,.85])
closed=np.array([1.405,.299,.85])
r0=closed-pivot
radius=np.linalg.norm(r0)

def coord(r):
    rr=r/np.linalg.norm(r)
    return np.array([[-rr[1],rr[0],0.],rr,[0.,0.,1.]])

def observed(p,e,aux):
    R,pos=estimate_base(p,np.array([.6,.30]),np.pi/4,e)
    tcp=pos+R@tcp_jacobian(p[16:22])[0]
    q=tcp-pivot
    proxy=coord(r0)@(tcp-closed)*1e3
    rad=(np.linalg.norm(q[:2])-radius)*1e3
    return tcp,proxy,rad,pos,aux[28],aux[30]

def main():
    model=mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/pull.mjb')
    d=mj.MjData(model)
    d.qpos[:]=model.key('home').qpos
    d.qpos[-1]=0.
    mj.mj_kinematics(model,d)
    assert np.allclose(d.site('door_single_front_handle').xpos,closed,atol=1e-10,rtol=0.)
    rows=[]
    for p in sorted((G/'jobs').glob('*/*/result.json')):
        j=p.parent.parent.name
        tag=p.parent.name
        if not ((j.startswith('panel') or j.startswith('dom')) and tag in ('refined','policy')
                or j.startswith('relief') and tag=='prior' or j.startswith('pitch') and tag=='pitch'):
            continue
        r=json.loads(p.read_bytes())
        if r['task']!='pull25':continue
        f=p.parent/'trace.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['trace'] and r['from_zero']
        with np.load(f,allow_pickle=False) as a:
            sen,ctrl,aux,qpos,s=(a[k] for k in ('sensor','control','aux','qpos','signals'))
        b=r['sw']
        assert b==int(np.flatnonzero(ctrl[:,3]>=4)[0])
        fresh=int(np.flatnonzero(ctrl[:b+1,5])[-1])
        engage=int(np.flatnonzero(ctrl[:,7])[0])
        assert not np.any(ctrl[engage+1:,5])
        for off in [-120,-18,0,5,10,90,133,150,180,190,200,205,210]:
            k=b+off
            if k<0 or k>=len(sen) or ctrl[k,3]>=6:continue
            # Rebuild the current RZ position using the returned pose history,
            # known fixture geometry and joint measurements. No scoring state enters observed().
            x,proxy,rad,pos,integral,gain=observed(sen[k,:52],ctrl[k,8:15],aux[k])
            # Use kinematics at this very observation, not the last 2 ms logged sample.
            d.qpos[:]=qpos[k];mj.mj_kinematics(model,d)
            tcp=d.site('p4_grasp').xpos.copy()
            handle=d.site('door_single_front_handle').xpos.copy()
            frame=coord(handle-pivot)
            truth=frame@(tcp-handle)*1e3
            xy_error=(pos[:2]-qpos[k,:2])*1e3
            assert abs(np.linalg.norm(handle-pivot)-radius)<1e-7
            err=frame@(x-tcp)*1e3
            rows.append(dict(job=j,tag=tag,tick=off,root=r['root'],arm_friction_label=r['load'],
                success=r['full'],early=r['early'],age_ms=20*(k-fresh),ms_to_actual_E4=2*(r['event_log'][3]['end_step']-10*k),
                estimated_closed_trz_mm=proxy.tolist(),estimated_ring_mm=rad,integral_mm=integral,gain=gain,
                actual_trz_mm=truth.tolist(),position_error_trz_mm=err.tolist(),base_error_xy_mm=xy_error.tolist(),
                actual_gap_mm=np.linalg.norm(truth),angle_deg=np.rad2deg(qpos[k,-1]),
                station_mm=np.linalg.norm(qpos[k,:2]-[.6,.3])*1000,est_station_mm=np.linalg.norm(pos[:2]-[.6,.3])*1000))
    print(json.dumps(rows,allow_nan=False))
if __name__=='__main__':main()
