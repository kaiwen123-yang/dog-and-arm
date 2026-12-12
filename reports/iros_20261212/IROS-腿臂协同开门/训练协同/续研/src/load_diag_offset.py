"""Read-only differential IK screening on archived D001 F1-RZ targets.
Each pose uses its own recorded baseline. No dynamics or causal policy evaluation.
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import mujoco as mj
from learning.b0.physics import ActionMap
from p4_fixed_door import IK
from scipy.spatial.transform import Rotation

P=Path('/root/autodl-tmp/iros-train-20261212-01a26974')
def read(f):return json.loads(f.read_text())
def sha(f):return sha256(f.read_bytes()).hexdigest()
def main():
    plan=read(P/'mech/plan.json')
    assert sha(P/'mech/plan.json')=='bf520fd61ba2cbf48d8b0de92a614113b527d75e07829d4f711bf4bce4a2d033'
    out={}
    for i,task in enumerate(('pull15','pull25','push15','push25')):
        side=task[:4]
        src=P.parent/f'mm06-obs-20261203/B/full/{i:04}/episode'
        files=[src/f'{k}.npy' for k in ('qpos','high9_applied','judge_phase')]
        assert [sha(f) for f in files]==plan['native']['templates'][task]
        qr,cmd,phase=[np.load(f,allow_pickle=False) for f in files]
        md=P.parent/f'mm09-20261210/B/native-models/{side}.mjb'
        assert sha(md)==plan['native']['models'][side]
        m=mj.MjModel.from_binary_path(str(md));a=ActionMap(m);d=mj.MjData(m);ik=IK(m)
        off=a.offset[16:22];sc=a.scale[16:22]
        idx0=int(np.flatnonzero(phase>=2)[0])
        for load in ('low','mid','high'):
            folder=P/f'mech/results/F1-{task}-00-{load}-RZ-original'
            r=read(folder/'result.json');key=r['job']
            assert sha(folder/'trace.npz')==r['trace']
            with np.load(folder/'trace.npz',allow_pickle=False) as f:
                w,ap=f['wave'],f['applied']
            eligible=np.where((w[::10,4]>=3)&(w[::10,4]<=5))[0][::10]
            stats={}
            trials=[(depth_mm,0,'fixed') for depth_mm in [1,2,2.6,3,4]]+[(0,-5,'fixed'),(0,5,'fixed')]
            trials += [(a0,0,'free') for a0 in [2.6,3.5]]
            for depth_mm,yaw_deg,solver in trials:
                errs=[]
                for k in eligible:
                    c=idx0+k-r['arm_tick']
                    ref=off+sc*cmd[c,2:8]
                    base=off+sc*ap[k,2:8]
                    d.qpos[:]=qr[c];d.qpos[ik.q]=ref
                    mj.mj_kinematics(m,d)
                    nominal=d.site_xpos[ik.site].copy();ori=d.site_xmat[ik.site].reshape(3,3).copy()
                    radial=nominal-np.array([1.5,-.425,.85])
                    tangent=np.cross([0.,0.,1.],radial)
                    slide=tangent-ori[:,1]*(tangent@ori[:,1]);slide/=np.linalg.norm(slide)
                    shift=-slide*depth_mm*.001
                    angle=Rotation.from_euler('z',yaw_deg,degrees=True).as_matrix()
                    d.qpos[ik.q]=base;mj.mj_kinematics(m,d)
                    base_xyz=d.site_xpos[ik.site].copy();base_R=d.site_xmat[ik.site].reshape(3,3).copy()
                    rel=base_R@ori.T
                    goal=base_xyz+rel@shift;goal_R=rel@angle@ori
                    ik.d.qpos[:]=d.qpos
                    if solver=='fixed':
                        q,pe,ae=ik.solve(goal,goal_R,ref,iterations=10)
                    else:
                        jp=np.zeros((3,m.nv));mj.mj_comPos(m,d)
                        mj.mj_jacSite(m,d,jp,None,ik.site)
                        jac=jp[:,ik.v]
                        q=base+jac.T@np.linalg.solve(jac@jac.T+np.eye(3)*1.e-5,rel@shift)
                        q=np.clip(q,ik.bounds[:,0],ik.bounds[:,1])
                        d.qpos[ik.q]=q;mj.mj_kinematics(m,d)
                        pe=np.linalg.norm(d.site_xpos[ik.site]-goal)
                        ae=Rotation.from_matrix(d.site_xmat[ik.site].reshape(3,3)@goal_R.T).magnitude()
                    d.qpos[ik.q]=ref+np.clip(q-ref,-.08,.08);mj.mj_kinematics(m,d)
                    actual=d.site_xpos[ik.site].copy()
                    errs.append([np.max(abs(q-ref)),pe*1000,ae,np.linalg.norm(actual-goal)*1000,np.max(abs(q-base))])
                x=np.array(errs)
                stats[f'{depth_mm}mm_{yaw_deg}deg_{solver}']=dict(n=len(x),peak_offset_rad=float(x[:,0].max()),
                    clip_count=int(np.sum(x[:,0]>.08)),rejected=int(np.sum((x[:,1]>=2)|(x[:,2]>=.03))),
                    peak_change_rad=float(x[:,4].max()),max_angle_deg=float(np.rad2deg(x[:,2].max())),
                    max_pos_error_after_clip_mm=float(x[:,3].max()))
            out[key]=stats
    print(json.dumps(out,allow_nan=False))

if __name__=='__main__':
    main()
