"""Verify the first full trial, matched counterfactuals and both estimators independently.
Source the D006 environment and use python -B crosscheck.py. No simulation or fitting.
"""
import json
from pathlib import Path
from n6_check import load, G, read, pair, sha
from effort_proxy import tcp_jacobian
from geo_rz import estimate_base
from scipy.spatial.transform import Rotation
from tx_model import Sense
import numpy as np

def first_change(v):
    p=np.flatnonzero(v)
    return int(p[0]) if len(p) else None

def observer(s,c,start,end,k):
    # No future states: net may see up to the current observation, the previous applied
    # command, and the two-state analytical estimate for the previous complete period.
    f=Sense(k,'mean')
    p=s[:end,:52];u=s[:end,52:75]
    flags=np.r_[False,np.maximum.accumulate(c[:end-1,3]>=4)]
    return f.batch(p,u,flags)[start:end]

def inspect(label):
    m,r,a=load(label)
    assert r['from_zero'] and r['origin']==0 and not r['truncated']
    g=a['signals'];w=a['wheel'];low=a['low']
    z=g[np.isin(g[:,0],[4,5])]
    mask=np.isin(g[:,0],[4,5])
    k,aux,v,c,s=r['sw'],a['aux'],a['qvel'],a['control'],a['sensor']
    assert k==np.flatnonzero(c[:,3]==4)[0]
    assert r['full']==(r['events']==12 and r['failure'] is None)
    assert r['early_ms']==max(0,r['event_log'][1]['end_step']*2-r['entry']['tick']*20)
    assert np.allclose(z[:,2]*1000,np.linalg.norm(z[:,8:11],axis=1)*1000,atol=1e-5)
    assert abs(z[:,2].max()*1000-r['max_tcp_mm'])<1e-6
    assert abs(z[:,1].max()-r['loaded_peak'])<1e-7
    stats=dict(job=label,root=r['root'],task=m['task'],load=m['load'],friction=m['friction'],arm=m['arm'],
        full=r['full'],events=r['events'],early=r['early_ms'],failure=r['violations'],max_angle=r['max_angle'],
        sec=r['steps']*.002,times=[e['time_s'] for e in r['event_log']],peak_N=r['loaded_peak'],
        position_mm=r['max_tcp_mm'],station_mm=float(1000*z[:,4].max()),max_heading_deg=float(z[:,5].max()),
        support_gap=int((z[:,17]==0).sum()),fingers_missing=int((z[:,6]==0).sum()),
        slip_max_mm_s=float(np.nanmax(np.hypot(w[mask,4:8],w[mask,8:12]))*1000),
        arm_limit_margin_rad=r['arm_margin'],leg_limit_margin_rad=r['leg_margin'],sha=r['trace'],initial_adjust=r['detail'].get('adjust'))
    if r['full']:
        assert stats['peak_N']<=6 and stats['position_mm']<=5 and not stats['support_gap']
        assert stats['station_mm']<=20 and stats['max_heading_deg']<=2
    if r['id']!='hybrid':return stats
    end=int(np.flatnonzero(c[:,3]>=6)[0])if (c[:,3]>=6).any()else len(c)
    assert aux.shape[1]==42 and r['cfg']['axial_observer']=='tx9'
    primary=observer(s,c,k,end,'body5')
    second=observer(s,c,k,end,'tx9')
    axis=tcp_jacobian(s[k:end-1,16:22])[2][:,:,-1]
    f=(second[1:]*axis).sum(1)
    D=np.r_[0.,np.cumsum(.02*(.18781047*f+.07461221*f*abs(f)))]
    err=[float(abs(primary-aux[k:end,1:4]).max()),float(abs(second-aux[k:end,38:41]).max()),
        float(abs(D-aux[k:end,28]).max()),float(abs(D[:-1]-aux[k+1:end,29]).max())]
    assert max(err)<5e-5,(label,err)
    initial=[]
    for i in (k-100,k-50,k-20,k):
        p=s[i,:52]
        R,b=estimate_base(p,np.array([.6,.30]),np.pi/4,c[i-1,8:15])
        tcp=b+R@tcp_jacobian(p[16:22])[0]
        initial.append([i-k,float((tcp[0]-1.405)*1000),float(g[i*10,8]*1000)])
    u=aux[k:end,34]
    stats.update(verified_ticks=len(D),max_residuals=err,integrated_peak_mm=float(D.max()),
        unload_start=first_change(u>0),unload_max_mm=float(u.max()),estimated_x_and_scored_tangent=initial,
        first_active_pose=first_change((low[:,:2]!=0).any(1)),sw=k,
        first_budget_use=first_change(aux[k:end,30]>0))
    return stats

def comparison(A,B):
    d=pair(A,B)
    _,ra,a=load(A);_,rb,b=load(B)
    n=min(len(a['applied']),len(b['applied']))
    sel=np.flatnonzero(np.isin(a['signals'][::10,0][:n],[4,5])&np.isin(b['signals'][::10,0][:n],[4,5]))
    def mx(key,sl):
        return float(abs(a[key][sel,sl]-b[key][sel,sl]).max())
    rot=lambda x:Rotation.from_quat(x['qpos'][sel][:,[4,5,6,3]]).as_euler('xyz',degrees=True)
    d['observed']={'paired_ticks':len(sel),'z_mm':mx('qpos',2)*1000,'attitude_deg':np.max(abs(rot(a)-rot(b)),axis=0).tolist(),
     'planar_mm':float(1000*np.max(np.linalg.norm(a['qpos'][sel,:2]-b['qpos'][sel,:2],axis=1))),
     'leg_rad':mx('sensor',slice(0,12)), 'wheel_rad_s':mx('sensor',slice(35,39)),
     'arm_rad':mx('sensor',slice(16,22)),'finger_m':mx('sensor',22)}
    return d

if __name__=='__main__':
    p=G/'plans/12full.json'
    keys=[key+':'+c['id']for key,s in read(p)['tasks'].items()for c in s['candidates']]
    rows=[inspect(k)for k in keys]
    assert len(rows)==34 and len({r['root']for r in rows})==2
    refs=[comparison('old03_conv:conv',f'old03_{k}:{k}')for k in ('arm','no_leg','no_wheel','hybrid')]
    refs.extend(comparison('old03_hybrid:hybrid',f'old03_{k}:{k}')for k in ('tx9','refined','time','no_sum'))
    refs.append(comparison('angle03:r12','end03:u6'))
    refs.append(pair('end03:u8','old03_conv:conv',True))
    for i in ('03','06'):
        refs.append(pair('D005:frozen'+i+':forward','old'+i+'_refined:refined'))
    print(json.dumps(dict(plan=sha(p),added_steps=0,training_updates=0,cases=len(rows),comparisons=refs,rows=rows),allow_nan=False))
