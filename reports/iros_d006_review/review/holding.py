"""Read-only transfer failure audit. Use identical reference indices on all four distinct roots.
All geometry, court timing and margins are retrospective. Never feed them into the controller.
"""
import json
from n6_check import load
from tx_model import Sense
from effort_proxy import tcp_jacobian
from geo_rz import estimate_base
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
M=mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/pull.mjb')
D=mj.MjData(M)
grip=M.site('door_single_front_handle').id;tcp=M.site('p4_grasp').id

def detail(name):
    m,r,a=load(name)
    assert r['from_zero']and not r['truncated']and r['task']=='pull25'and m['friction']==3.2
    cfg=r['cfg'].get('routes',{}).get('pull25',r['cfg'])
    assert cfg==base
    g,v,c,s=a['signals'],a['aux'],a['control'],a['sensor']
    k=r['sw'];end=np.flatnonzero(c[:,3]>=6);stop=int(end[0])if len(end)else len(c)
    j=np.arange(k,stop)
    h=v[j];p=s[:stop,:52];u=s[:stop,52:75]
    flags=np.r_[False,np.maximum.accumulate(c[:stop-1,3]>=4)]
    z=Sense('tx9','mean').batch(p,u,flags)[k:stop]
    fb=Sense('body5','mean').batch(p,u,flags)[k:stop]
    check=np.max(abs(z-h[:,38:41]));assert check<5e-5 and np.max(abs(fb-h[:,1:4]))<5e-5
    f=(z[1:]*tcp_jacobian(p[k:stop-1,16:22])[2][:,:,-1]).sum(1)
    d=np.r_[0.,np.cumsum(.02*(.18781047*f+.07461221*f*abs(f)))]
    assert np.max(abs(h[:,28]-d))<.0001
    # Recompute the bounded response from only previously filtered values and the public reference.
    def fade(x):
        x=np.clip(x,0.,1.)
        return x**3*(10-15*x+6*x*x)
    sched=fade((h[:,0]-cfg['start'])/cfg['window'])
    val=fade((np.r_[0.,d[:-1]]-cfg['d0'])/cfg['ds'])
    assert np.max(abs(h[:,30]-val*sched))<1.e-5
    unload=int(np.flatnonzero(h[:,34]>0)[0])
    end_step=int(r['event_log'][5]['end_step'])if r['events']>=6 else r['steps']
    assert int(r['detail']['unload_start'])==unload
    y=[]
    for t in j:
        D.qpos[:]=a['qpos'][t];mj.mj_kinematics(M,D)
        diff=D.site_xpos[tcp]-D.site_xpos[grip]
        tool=D.site_xmat[tcp].reshape(3,3)
        zeta=tool[:,2]
        y.append(float(diff@zeta*1.e3))
    init_theta=np.arctan2(.724,-.095)
    theta=init_theta+np.deg2rad(g[:,3])
    ft=g[:,14]*np.sin(theta)-g[:,15]*np.cos(theta)
    fr=g[:,14]*np.cos(theta)+g[:,15]*np.sin(theta)
    pts=[]
    for t in (0,44,92,105,115,140,160,180,190,200,205,209,210,211,212,213,214,215,220,226,232,240,250):
        if t>=len(h):continue
        ii=k+t;jj=ii*10;row=g[jj]
        Q,b=estimate_base(s[ii,:52],np.array([.6,.30]),np.pi/4,c[ii-1,8:15])
        xyz=b+Q@tcp_jacobian(s[ii,16:22])[0]
        pts.append(dict(tick=t,angle=row[3],speed_deg_s=np.rad2deg(row[13]),gap_mm=1000*row[2],
          tan_mm=1000*row[8],rad_mm=1000*row[9],z_mm=1000*row[10],f_N=row[1],obs_N=h[t,4],
          force_trz_N=[ft[jj],fr[jj],row[16]],z_tool_mm=y[t],travel_mm=y[0]-y[t],D_mm=d[t],
          upper_margin_mm=5-row[2]*1000,est_tcp=xyz.tolist(),response=h[t,30],release_mm=h[t,34]))
    # Align the last in-range simulated sample before one trajectory is terminated.
    q=g[end_step-1]
    return dict(key=name,root=r['root'],sha=r['trace'],events=r['events'],full=r['full'],early=r['early'],
        elapsed_s=end_step*.002,begin_s=k*.02,ek_ms=(end_step-10*k)*2,advance_command=cfg['boost'],ik_fail=r['ikfail'],
        pre_x=float(r['detail']['pre_x'])*1000,pre_gain=r['detail']['trim'],adjust=r['detail']['adjust'],
        D90=d[90],Dthreshold=cfg['d0']+cfg['ds'],saturation_tick=int(np.flatnonzero(val>=1)[0]),
        full_boost_tick=int(np.flatnonzero(h[:,30]>=1.-1e-7)[0]),onset=unload,release_time_s=(k+unload)*.02,
        delay_after_relief_ms=2*(end_step-10*(k+unload)),max_relief_mm=h[:,34].max(),
        terminal=dict(angle=q[3],speed_deg_s=np.rad2deg(q[13]),gap_mm=q[2]*1000,force_N=q[1],error_mm=(q[8:11]*1000).tolist()),
        points=pts)
if __name__=='__main__':
    base=load('pitch03:pitch')[1]['cfg']
    data=[detail(k)for k in ('pitch03:pitch','pitch06:pitch','panel41_hi:policy','panel45_hi:policy')]
    assert len(set(v['root']for v in data))==4
    print(json.dumps(dict(rows=data,training_updates=0,physics_steps=0),allow_nan=False))
