"""Read-only 902/920 comparison from the first four registered waves.
Run in iros-dynamic-20261216. JSON goes only to stdout. No MuJoCo or policy import.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np


def check(ok,context):
    if not ok:
        raise ValueError(context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def load(r,folder,items,expected):
    path=Path(folder)/(r['id']+'.npz')
    with np.load(path,allow_pickle=False) as source:
        vals=[source[key] for key in items]
    blob=path.read_bytes() if folder=='decisions' else b''.join(v.tobytes() for v in vals)
    check(sha(blob)==r[expected] and all(np.isfinite(x).all() for x in vals),path)
    return [a.astype(float) for a in vals]


def summarize_panel():
    reg=read('delivery/registry.json')
    panel={}
    for j in range(1,5):
        tag=f'joint{j:02d}'
        plan=read('delivery/'+tag+'.plan.json')
        status=read('delivery/'+tag+'.verified.json')
        check(sha(json.dumps(plan['jobs'],sort_keys=True).encode())==reg['hashes'][tag],tag)
        check(reg['version']==plan['build']==status['build'] and len(plan['jobs'])==status['count']==72,tag)
        for k in plan['jobs']:
            i=k['env']['slot']
            profile=k['profile']
            name=f"{k['group']}-{k['task']}-{i}-both-{profile}-p6"
            r=read('receipts/'+name+'.json')
            check(r['build']==reg['version'] and r['case']==k and name==r['id'],name)
            cell=panel.setdefault(f'{i}/{profile}',{})
            g=int(k['group'][-1])
            check(g not in cell,name+' duplicate')
            cell[g]=r
    check(len(panel)==48,'wrong panel')
    for key,cell in panel.items():
        check(sorted(cell)==list(range(6)),key)
        for r in cell.values():
            check(all(r[x]==cell[0][x] for x in ('opening','prefix','initial','task','profile','off_tick')),key)
            check(r['case']['env']==cell[0]['case']['env'],key)
    pairs={}
    for i,j in [(0,1),(0,3),(1,3),(2,3),(4,3),(5,3)]:
        pairs[f'{i}->{j}']=dict(gains=[k for k,v in panel.items() if not v[i]['pass_strict'] and v[j]['pass_strict']],
                  losses=[k for k,v in panel.items() if v[i]['pass_strict'] and not v[j]['pass_strict']],
                  same_digest=sum(v[i]['digest']==v[j]['digest'] for v in panel.values()))
    return panel,dict(version=reg['version'],success=[sum(v[i]['pass_strict'] for v in panel.values()) for i in range(6)],
       continuous=[sum(v[i]['pass_strict'] and not v[i]['off_fingers'] for v in panel.values()) for i in range(6)],
       pairs=pairs,other_profiles={k:[v[g]['failure'] or 'pass' for g in range(6)] for k,v in panel.items()
                                 if k.startswith(('902/','920/'))})


def analyze(r):
    y,=load(r,'films',['sample'],'physical_sha')
    c,=load(r,'contacts',['sample'],'contact_trace_sha')
    x,d=load(r,'snapshots',['x','door'],'trace_sha')
    q,=load(r,'decisions',['sample'],'decision_sha')
    start=r['opening']
    n=r['open_steps']
    iy=y[:,0].astype(int)-start
    ix=x[:,0].astype(int)-start
    jq=q[:,0].astype(int)
    check(n==len(c) and np.array_equal(d[:n,0],c[:,0]) and np.array_equal(c[:,0],np.arange(n)),r['id'])
    check(np.array_equal(iy[y[:,65]==1][::5],jq) and np.array_equal(iy[y[:,65]==1],ix[ix<n]),r['id'])
    check(np.array_equal(c[iy[y[:,65]==1],5:7],y[y[:,65]==1,60:62]),r['id'])
    env=r['case']['env']
    pull=r['task']=='pull60'
    ref=y[y[:,65]==1][0]
    w,x0,y0,z0=ref[4:8]
    axis=np.array([1.-2*(y0**2+z0**2),2.*(x0*y0+z0*w)])
    axis/=np.linalg.norm(axis)
    forward=(y[:,1:3]-ref[1:3])@axis*1000
    events={k:round(s*500)-start for k,s in r['events']}
    offset=math.atan2(.095 if pull else -.095,.724)
    phi=d[ix,1]+offset
    est=x[:,40]*np.cos(phi)+x[:,41]*np.sin(phi)
    orth=x[:,41]*np.cos(phi)-x[:,40]*np.sin(phi)
    def appl(j):
        if r['profile']=='quiet' or j<env['onset']:
            return 0.
        cut=r['off_tick']
        return -env['torque_Nm']*min(1.,(j-env['onset']+1)/env['ramp'])*max(0.,1.-max(0,j-cut-1499)/env['slow_fall'])
    def sample(j):
        l=int(np.searchsorted(iy,j,'right')-1)
        h=int(np.searchsorted(jq,j,'right')-1)
        p=y[l]
        row=dict(t_ms=2*j,pose_ms=int(2*iy[l]),body_mm=forward[l],body_height_mm=(p[3]-ref[3])*1000,
                 width_mm=1000*(p[30]-p[31]),ref_mm=p[66]*1000,leg_scale=p[67],
                 torque_schedule_Nm=appl(j),wheel_cmd_rad_s=float(np.max(abs(p[36:49:4]))),
                 pose_angle_deg=math.degrees(p[32]),pose_fingers_N=p[60:62].tolist(),pose_net_N=np.linalg.norm(p[62:65]))
        if j<n:
            sl=slice(max(0,j-49),j+1)
            samples=(ix<=j)&(ix>j-50)
            row.update(angle_deg=c[j,8],speed_deg_s=math.degrees(d[j,2]),depth_mm=c[j,1],
               gap_mm=d[j,4],net_N=d[j,3],peak100_N=float(np.max(d[sl,3])),fingers_N=c[j,5:7].tolist(),
               min_finger100_N=float(np.min(c[sl,5:7])),force_t100_N=float(est[samples].mean()),
               force_radial100_N=float(orth[samples].mean()),force_z100_N=float(x[samples,42].mean()),
               force_mag100_N=float(np.linalg.norm(x[samples,40:43],axis=1).mean()),
               estimate_count=int(samples.sum()),dwell_low100=int(np.sum(c[sl,7]==0)))
            if h>=0:
                row.update(decision_ms=int(jq[h]*2),gates=q[h,2:6].tolist(),choice=int(q[h,6]),
                     target_velocity=q[h,15:19].tolist(),filtered_velocity=q[h,19:23].tolist(),
                     target_pose=q[h,23:27].tolist(),measured_along_m=q[h,27])
        return row
    out={k:r[k] for k in ('id','prefix','initial','digest','failure','last','open_steps','door_deg','peak_N',
            'tcp_mm','release_peak_N','peak_loaded_N','off_fingers','observed_X_N','switch_on','mode_time',
            'normal_mm','refresh_count','low_at','allocation','contact','arm_min_rad')}
    impulse=math.fsum(appl(j) for j in range(r['steps']-start))*.002
    check(abs(impulse-r['applied_impulse_Nms'])<1e-8,r['id']+' applied loading mismatch')
    out.update(end_ms=2*(r['steps']-start),end_phase_ms={k:v*2 for k,v in events.items()},
               applied_impulse_Nms=impulse,opening_step=start,
               open_min_finger_N=float(c[:,5:7].min()),open_peak_N=float(d[:n,3].max()),
               peak_tick=sample(int(d[:n,3].argmax())),end_open=sample(n-1),
               max_solver_velocity=np.max(abs(q[:,15:19]),axis=0).tolist(),
               max_solver_pose=np.max(abs(q[:,23:27]),axis=0).tolist())
    pos=np.flatnonzero(np.any(q[:,15:19]!=0.,axis=1))
    out['first_request']=sample(int(jq[pos[0]])) if len(pos) else None
    if pull:
        at=[400,2199,2950,4000,4250,4750,5250,5500,5718,5767,5768]
        out['angle_match']={str(angle):sample(int(np.flatnonzero(c[:,8]>=angle)[0]))
                            for angle in (10,20,27,28,30,33,34,34.7) if c[:,8].max()>=angle}
    else:
        at=[env['onset']-1,env['onset']+150,r['off_tick']-1,r['off_tick']+150,4250,4650,4739,4925,5125,5325,5465]
        free=np.flatnonzero((iy>=events['hold'])&(y[:,60]<=.01)&(y[:,61]<=.01))
        check(len(free)>0,r['id']+' no sampled release')
        out['release_start']=sample(events['hold'])
        out['prior_release_sample']=sample(int(iy[free[0]-1]))
        out['first_both_low']=sample(int(iy[free[0]]))
        out['below_friction_ms']=next(2*j for j in range(r['off_tick'],r['off_tick']+3000)
                                       if abs(appl(j))<=env['friction_Nm'])
        out['release_plus_900ms']=sample(events['hold']+450)
        out['last_available_before_common_stop']=sample(5470)
    out['timeline']={str(k*2):sample(k) for k in at}
    return out,(iy,y,ix,x,q)


def delta(a,b):
    ta,y,tx,x,u=a
    tb,z,tb2,x2,v=b
    def compare(t1,t2,a,b,eps):
        n=min(len(t1),len(t2))
        check(np.array_equal(t1[:n],t2[:n]),'timing changed')
        ids=np.flatnonzero(np.max(abs(a[:n]-b[:n]),axis=1)>eps)
        return int(t1[ids[0]]*2) if len(ids) else None
    return dict(base_mm_gt_1=compare(ta,tb,y[:,1:3],z[:,1:3],.001),
        base20micron=compare(ta,tb,y[:,1:3],z[:,1:3],.00002),
        arm_cmd=compare(ta,tb,y[:,49:55],z[:,49:55],1e-6),
        wheel_cmd=compare(ta,tb,y[:,36:49:4],z[:,36:49:4],1e-6),
        finger_load_0p1N=compare(ta,tb,y[:,60:62],z[:,60:62],.10),
        estimate_0p1N=compare(tx,tb2,x[:,40:43],x2[:,40:43],.10),
        solver=compare(u[:,0],v[:,0],u[:,15:19],v[:,15:19],1e-6))


def main():
    check(len(os.sched_getaffinity(0))==1 and os.sched_getscheduler(0)==os.SCHED_IDLE,'set one idle CPU')
    panel,out=summarize_panel()
    for tag in ('920/sustain','902/quiet'):
        cases=panel[tag]
        rows={}
        trace={}
        for g in sorted(cases):
            rows[g],trace[g]=analyze(cases[g])
        times={f'{a}-{b}':delta(trace[a],trace[b]) for a,b in [(0,1),(0,3),(1,3),(2,3),(3,4),(3,5)]}
        out[tag]=dict(environment=cases[0]['case']['env'],rows=rows,first_difference_ms=times)
    print(json.dumps(out,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    main()
