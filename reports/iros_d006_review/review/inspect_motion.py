"""Independent D006 motion analysis. Run in src/env.sh with python -B inspect_motion.py.
Only load authenticated traces. Reconstruct 20 ms predictions and the 2 ms judge separately.
"""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation
from n6_check import load, pair
from tx_model import Sense
from effort_proxy import tcp_jacobian
import mujoco as mj
m=mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/pull.mjb')
d=mj.MjData(m)
tcp=m.site('p4_grasp').id
h=m.site('door_single_front_handle').id
nets={}
def get(key):
    if key not in nets:nets[key]=Sense(key,'mean')
    return nets[key]
def trace(k):
    meta,r,a=load(k)
    assert r['task']=='pull25' and meta['friction']==3.2
    s,aux,c,p,q=(a[f]for f in ('signals','aux','control','sensor','qpos'))
    sw=r['sw']
    assert sw==np.flatnonzero(c[:,3]==4)[0]
    end=int(np.flatnonzero(c[:,3]>=6)[0])if (c[:,3]>=6).any()else len(c)-1
    lo,hi=sw*10,min(end*10+10,len(s))
    I=np.arange(sw,end+1)
    J=np.arange(lo,hi)
    assert (s[J,0]>=3).all()
    hold=s[s[:,0]==5]
    f=s[:,14:17]
    # Derive handle radius from a kinematic evaluation, no logged angle in control.
    d.qpos[:]=q[sw];mj.mj_kinematics(m,d)
    radius=d.site_xpos[h]-d.xanchor[-1]
    angle=np.arctan2(radius[1],radius[0])+np.deg2rad(s[:,3]-s[lo,3])
    ft=np.sin(angle)*f[:,0]-np.cos(angle)*f[:,1]
    fr=np.cos(angle)*f[:,0]+np.sin(angle)*f[:,1]
    assert np.allclose(ft**2+fr**2+f[:,2]**2,s[:,1]**2,atol=1e-7)
    # Recompute estimator on the same archived observations with no logged force.
    sensor=p[:end+1]
    enable=np.r_[False,np.maximum.accumulate(c[:end,3]>=4)]
    method=r['cfg'].get('sense')
    match=None; check=None
    if method in ('tx5','tx9','body5','body9','analytic'):
        pred=get(method).batch(sensor[:,:52],sensor[:,52:75],enable)
        match=float(np.abs(pred[sw:end]-aux[sw:end,1:4]).max())
        assert match<5.e-5,(k,method,match)
        axis=tcp_jacobian(sensor[sw:end,16:22])[2][:,:,-1]
        fz=(pred[sw+1:end]*axis[:-1]).sum(1)
        proxy=np.cumsum(.02*(.18781047*fz+.07461221*abs(fz)*fz))
        if aux.shape[1]>=31 and r['cfg'].get('mode')=='axial':
            check=float(abs(proxy-aux[sw+1:end,28]).max())
            assert check<2.e-4,(k,check)
    x=[]
    for i in I:
        d.qpos[:]=q[i];mj.mj_kinematics(m,d)
        rot=d.site_xmat[tcp].reshape(3,3)
        tang=np.r_[-np.sin(angle[i*10]),np.cos(angle[i*10]),0.]
        err=d.site_xpos[tcp]-d.site_xpos[h]
        assert abs(err@tang-s[i*10,8])<2.e-6
        zeta=Rotation.from_quat(np.roll(q[i,3:7],-1)).as_euler('xyz',degrees=True)
        v=aux[i];j=i*10
        x.append([i-sw,*s[j,[3,13]],*s[j,8:11]*1e3,s[j,2]*1e3,s[j:j+10,1].max(),ft[j],fr[j],f[j,2],
            *(err@rot)*1.e3,*(tang@rot),q[i,2]*1000,*zeta[:2],v[4],v[28] if len(v)>28 else 0.,
            v[0]+v[7],*s[j,11:13],s[j,4]*1000])
    x=np.array(x)
    def window(start,stop):
        K=J[(J>=lo+10*start)&(J<lo+10*stop)]
        if len(K)==0:return None
        peak=int(K[s[K,1].argmax()])
        return dict(peak_substep=peak,peak_N=float(s[peak,1]),at_peak_N=[ft[peak],fr[peak],f[peak,2]],
            offaxis_rms_N=float(np.mean(fr[K]**2+f[K,2]**2)**.5),tangent_mean=float(ft[K].mean()))
    history={}
    for n in (5.,10.,15.,20.,23.):
        u=np.flatnonzero(x[:,1]>=n)
        if len(u):history[str(int(n))]=x[u[0]].round(6).tolist()
    C=r['cfg'];e=r['event_log']
    assert r['full']==(len(e)==12 and not r['failure'])
    return dict(id=k,root=r['root'],trace=r['trace'],joint_origin=r['origin'],full_start=r['from_zero'],truncated=r['truncated'],
        early_ms=r['early_ms'],events=r['events'],E12=r['full'],times=[z['time_s']for z in e],
        terminal_seconds=r['steps']*.002,sw=sw,max_angle=r['max_angle'],limit=r['violations'],angle_add=C.get('turn_deg',0.),
        peak_N=r['loaded_peak'],tcp_mm=r['max_tcp_mm'],last_mm=r['last_error_mm'],ik_rejected=r['ikfail'],
        hold_time_s=len(hold)*.002,observer=method,match_N=match,drift_match_mm=check,
        z_change_mm=float(x[-1,13]-x[0,13]),predict_mm=-float(x[-1,21]),stages=history,
        phases={f'{a}-{b}':window(a,b)for a,b in ((46,66),(66,86),(86,106),(106,126),(126,146),(146,166),(166,186),(186,206),(206,240))},
        curve=np.vstack((x[:-1:3],x[-1:])).round(6).tolist())
if __name__=='__main__':
    cols='tick angle_deg velocity_rad_s tan_mm rad_mm height_mm norm_mm peak_N tangential_N radial_N vertical_N tool_x_mm tool_y_mm tool_z_mm projection_x projection_y projection_z z_mm roll_deg pitch_deg sensed_tan_N proxy_mm reference pad1_N pad2_N station_mm'.split()
    keys=sys.argv[1:] or [p+i+':'+tag for i in ('03','06')for p,tags in [('turn',('neg12','neg6','pos4','pos8','pg')),
        ('positive',('carry','attn')),('angle',('r10','r12','e12','r15','r18','r21','r24')),('stay',('grip','sprint')),('axial',('attn','clockD','zeroD'))]for tag in tags]
    pairs=[] if len(sys.argv)>1 else [pair(f'turn{i}:neg12',f'turn{i}:pos8')for i in ('03','06')]
    print(json.dumps(dict(physics_steps=0,training_updates=0,columns=cols,pairs=pairs,rows=[trace(k)for k in keys]),allow_nan=False))
