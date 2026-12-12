"""F1 original-site audit. Read-only D54. No integration, training, render or new trials."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import mujoco as mj
from learning.b0.physics import ActionMap

P=Path('/root/autodl-tmp/iros-train-20261212-01a26974')
MECH=P/'mech'
def read(f): return json.loads(f.read_text())
def sha(f): return sha256(f.read_bytes()).hexdigest()
def arc(p):
    v=p-np.array([1.5,-.425,.85])
    r=v/np.linalg.norm(v)
    t=np.array([-r[1],r[0],0.])
    return np.array([t,r,[0.,0.,1.]])
def vec(x):return [round(float(z),4) for z in x]
def head(model,side):
    m=model; a=ActionMap(m); d=mj.MjData(m)
    grip=m.site('p4_grasp').id
    h=m.site('door_single_'+('front' if side=='pull' else 'back')+'_handle').id
    return a,d,grip,h

def crosscheck():
    """Check low-load sign proxy against actual retained GEO1 joint states. No new scenes."""
    out={}
    for i,task in enumerate(('pull15','pull25','push15','push25')):
        side=task[:4]
        model_path=P.parent/f'mm09-20261210/B/native-models/{side}.mjb'
        m=mj.MjModel.from_binary_path(str(model_path))
        a,d,grip,h=head(m,side)
        folder=P/f'geo1/dev-{i:03}'
        r=read(folder/'result.json')
        assert r['task']==task and sha(folder/'trace.npz')==r['trace']
        with np.load(folder/'trace.npz',allow_pickle=False) as f:
            w,ap,qpos=f['signals'],f['applied'],f['qpos']
        src=P.parent/f'mm06-obs-20261203/B/full/{i:04}/episode'
        qr,cmd,phase=[np.load(src/f'{k}.npy',allow_pickle=False) for k in ('qpos','high9_applied','judge_phase')]
        idx0=int(np.flatnonzero(phase>=2)[0])
        qa=a.q[16:22]; dofs=a.dof[16:22]; ids=a.actuator_ids[16:22]
        off=a.offset[16:22]; sc=a.scale[16:22]; kp=m.actuator_gainprm[ids,0]; kv=-m.actuator_biasprm[ids,2]
        x=[]
        for k in np.flatnonzero(w[::10,0]==4):
            ix=idx0+k-r['entry']['tick']-1
            d.qpos[:]=qpos[k]
            mj.mj_kinematics(m,d)
            p=d.site_xpos[grip].copy();handle=d.site_xpos[h].copy()
            axes=arc(handle)
            err=axes@(p-handle)*1000
            assert abs(np.linalg.norm(err)-w[10*k,2]*1000)<.001
            d.qpos[qa]=off+sc*ap[k-1,2:8]
            mj.mj_kinematics(m,d)
            issued=axes@(d.site_xpos[grip]-handle)*1000
            d.qpos[:]=qr[ix];d.qpos[qa]=off+sc*cmd[ix,2:8]
            mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
            nominal=axes@(d.site_xpos[grip]-handle)*1000
            J=np.zeros((3,m.nv));mj.mj_jacSite(m,d,J,None,grip)
            J=axes@J[:,dofs]
            v=sc*(ap[k-1,2:8].astype(float)-ap[k-2,2:8])/.02
            drag=J@((kv/kp)*v)*1000
            C=(J/kp)@J.T*1000
            omega=np.deg2rad(w[10*k,3]-w[10*k-10,3])/.02
            pullback=C[:,0]*(.1+.3*omega)/.7302
            prediction=nominal-drag-pullback
            rot=d.site_xmat[grip].reshape(3,3)
            n=axes@rot[:,1]
            s=np.array([1.,0.,0.])-n[0]*n;s/=np.linalg.norm(s)
            x.append([*err,*prediction,*issued,*nominal,err@s,err@n,prediction@s,prediction@n])
        x=np.asarray(x)
        z=x[-10:]
        out[task]=dict(frames=len(x),last200ms_actual_t_r_z_mm=vec(z[:,:3].mean(0)),
            last200ms_predicted_t_r_z_mm=vec(z[:,3:6].mean(0)),
            last200ms_actual_s_n_mm=vec(z[:,12:14].mean(0)),
            last200ms_predicted_s_n_mm=vec(z[:,14:16].mean(0)),
            first200ms_actual_s_n_mm=vec(x[:10,12:14].mean(0)),
            tangent_abs_error_mm_p50_p95_max=vec(np.quantile(abs(x[:,0]-x[:,3]),[.5,.95,1])),
            s_abs_error_mm_p50_p95_max=vec(np.quantile(abs(x[:,12]-x[:,14]),[.5,.95,1])),
            arm_world_command_error_p95_mm=vec(np.quantile(abs(x[:,6:9]-x[:,9:12]),.95,axis=0)))
    return out

def audit():
    digest=sha(MECH/'plan.json')
    assert digest=='bf520fd61ba2cbf48d8b0de92a614113b527d75e07829d4f711bf4bce4a2d033'
    plan=read(MECH/'plan.json')['native']
    out={}
    for i,task in enumerate(('pull15','pull25','push15','push25')):
        side=task[:4]
        path=P.parent/f'mm09-20261210/B/native-models/{side}.mjb'
        assert sha(path)==plan['models'][side]
        m=mj.MjModel.from_binary_path(str(path))
        a,d,grip,h=head(m,side)
        src=P.parent/f'mm06-obs-20261203/B/full/{i:04}/episode'
        files=[src/f'{k}.npy' for k in ('qpos','high9_applied','judge_phase')]
        assert [sha(f) for f in files]==plan['templates'][task]
        qr,cmd,phase=[np.load(f,allow_pickle=False) for f in files]
        idx0=int(np.flatnonzero(phase>=2)[0])
        qa=a.q[16:22]; dofs=a.dof[16:22]; ids=a.actuator_ids[16:22]
        off=a.offset[16:22]; sc=a.scale[16:22]; kp=m.actuator_gainprm[ids,0]; kv=-m.actuator_biasprm[ids,2]
        hinge=m.joint('door_single_hinge').qposadr.item()
        for mode in ('RZ','FX'):
            for load in ('low','mid','high'):
                folder=MECH/f'results/F1-{task}-00-{load}-{mode}-original'
                r=read(folder/'result.json')
                assert r['plan']==digest and sha(folder/'trace.npz')==r['trace'] and not r['revocations']
                with np.load(folder/'trace.npz',allow_pickle=False) as f:
                    w,ap=f['wave'],f['applied']
                assert r['interp_tick']-r['arm_tick']+idx0==int(np.flatnonzero(phase>=4)[0])
                ids_open=np.flatnonzero(w[:,4]==4)
                op=w[ids_open]
                row=dict(full=r['full'],steps=r['steps'],events=r['events'],reason=r.get('failure'),
                    last=r['first_failure'] or r['events_log'][5],
                    bilateral_fraction=float(op[:,6].mean()),peak_open_N=float(op[:,0].max()),
                    e4=r['events_log'][3],duration_open_s=.002*len(op))
                out[folder.name]=row
                if mode!='RZ':
                    continue
                assert r['counts'].get('ikfail',0)==0
                samples=[]
                for step in ids_open[ids_open%10==0]:
                    k=int(step)//10
                    c=idx0+k-r['arm_tick']
                    # At start of this action the previous 20 ms interpolation has just completed.
                    ix=c-1
                    d.qpos[:]=qr[ix]
                    d.qpos[hinge]=np.deg2rad(float(w[step,3]))
                    d.qpos[qa]=off+sc*cmd[ix,2:8]
                    mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
                    target=d.site_xpos[grip].copy();handle=d.site_xpos[h].copy()
                    axes=arc(handle)
                    rel=axes@(target-handle)*1000
                    close=axes@d.site_xmat[grip].reshape(3,3)[:,1]
                    J=np.zeros((3,m.nv));mj.mj_jacSite(m,d,J,None,grip)
                    J=axes@J[:,dofs]
                    v=sc*(ap[k-1,2:8].astype(float)-ap[k-2,2:8])/.02
                    servo_drag=(J@((kv/kp)*v))*1000
                    C=(J/kp)@J.T*1000
                    pullback=C[:,0]*(r['friction_Nm']+.3*w[step,11])/.7302
                    proxy=rel-servo_drag-pullback
                    clipping=max(abs(sc*(ap[k-1,2:8]-cmd[ix,2:8])))
                    samples.append([step*.002,w[step,3],w[step,0],w[step,1]*1000,*rel,*servo_drag,*pullback,*proxy,
                                    *close,C[0,0],np.linalg.norm(C[0])*w[step,0],clipping,w[step,11]])
                x=np.array(samples)
                end=x[-10:]
                row.update(last200ms=vec(np.mean(end,axis=0)),peak_arm_offset_rad=float(x[:,21].max()),
                    pre_failure_1s=vec(np.mean(x[-60:-50],axis=0)),end=vec(x[-1]),
                    elapsed_samples=[vec(v) for v in x[::25]])
    return out

if __name__=='__main__':
    result=audit()
    result['columns']=['time_s','hinge_deg','net_N','TCP_norm_mm','nominal_t_mm','nominal_r_mm','nominal_z_mm',
      'damping_t_mm','damping_r_mm','damping_z_mm','elastic_t_mm','elastic_r_mm','elastic_z_mm',
      'proxy_t_mm','proxy_r_mm','proxy_z_mm','close_t','close_r','close_z','Ctt_mm_per_N','row_norm_times_force_mm',
      'arm_offset_rad','hinge_rad_s']
    result['geo1_crosscheck']=crosscheck()
    print(json.dumps(result,allow_nan=False))
