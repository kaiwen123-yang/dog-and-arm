"""D006 frozen policy comparison. Logged from-zero sensor and 2 ms verdict peaks per 20 ms.
Only display simultaneous samples in the active contact region. No trajectory extension.
"""
from n6_check import load,pair
from scipy.spatial.transform import Rotation
import json,numpy as np,sys

def series(label):
    m,r,a=load(label)
    assert r['from_zero'] and not r['origin'] and not r['truncated']
    g=a['signals'];k=int(r['sw']);c=a['control'];n=r['steps']
    stop=int(np.flatnonzero(g[:,0]>=6)[0])if (g[:,0]>=6).any()else n
    start=r['event_log'][3]['end_step']
    sel=np.arange(k-16,min((stop+9)//10,len(c)))
    z=a['qpos'];euler=Rotation.from_quat(z[:,[4,5,6,3]]).as_euler('xyz',degrees=True)
    phase=a['aux'];low=a['low'];u=a['applied'];p=a['sensor']
    x=[]
    for i in sel:
        j=min(stop,10*(i+1));segment=g[i*10:j];b=segment[-1]
        v=phase[i]
        tx=bool(r['detail'].get('axial_observer')=='tx9')
        # State at tick i; indicator peaks cover only the completed native intervals shown.
        x.append([j*.002,b[3],max(segment[:,1]),max(segment[:,2])*1000,b[8]*1000,b[9]*1000,b[10]*1000,
                  v[4],v[28] if len(v)>=31 else None,1000*low[i,0],1000*low[i,1],1000*a['roll'][i],
                  1e3*(z[i,2]-z[k,2]),1e3*(euler[i,1]-euler[k,1])*np.pi/180.,
                  u[i,0]*1e3,u[i,1]*1e3,1e3*b[4],v[34] if len(v)>=42 else None,
                  b[11]+b[12],np.rad2deg(b[13]),b[0],np.max(np.abs(p[i,:12]-p[k,:12]))*180./np.pi])
    assert abs(max(w[3]for w in x if w[0]>(start*.002))-r['max_tcp_mm'])<.01
    rounded=[[round(float(v),5)if v is not None else None for v in w] for w in x]
    return dict(label=label,root=m['root'],trace=r['trace'],full=r['full'],early_ms=r['early_ms'],start_tick=k,
        events=r['events'],steps=n,results=[r['max_angle'],r['loaded_peak'],r['max_tcp_mm']],cause=r['violations'],
        times=[e['time_s']for e in r['event_log']],tx=tx,points=rounded)

if __name__=='__main__':
    groups={}
    for n in ('03','06','41','45'):
        names=('conv','tx9','time','zeroD','no_leg','no_wheel','arm','fixed','analytic','clock')
        if n in ('03','06'):
            base=f'pitch{n}:pitch'
            jobs=dict(hybrid=base,refined=f'old{n}_refined:refined')
            if n=='06':names+=('no_pre_v','no_loaded_v','no_pre_pose','no_loaded_pose')
            jobs.update({k:f'cause{n}_{k}:{k}'for k in names})
        else:
            base=f'panel{n}_hi:policy'
            jobs=dict(hybrid=base,refined=f'panel{n}_hi:refined')
            jobs.update({k:f'cut{n}_hi:{k}'for k in names})
        groups[n]=dict(series={k:series(v)for k,v in jobs.items()},pairs={k:pair(base,v)for k,v in jobs.items()if v!=base})
    print(json.dumps(dict(columns='s angle_deg force_peak_N tcp_max_mm tang_mm rad_mm dz_mm sensed_N axial_mm z_req_mm pitch_req_mrad roll_req_mrad z_mm pitch_mrad vx_mm_s wz_mrad_s station_mm relief_request_mm normal_N speed_deg_s stage leg_change_deg'.split(),
        groups=groups),allow_nan=False,separators=(',',':')))
