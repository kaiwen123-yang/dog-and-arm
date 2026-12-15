"""Static reference algebra only. No dynamics, controller loop or device IO.

Pass the original P6 tree as argument 1. No argument uses ./shadow.
Conventions: SI, rotations act on column vectors; T_WB maps base to world.
"""
import hashlib, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import yaml

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('shadow')
files={
 'sim/scenes/assembly_preview.xml':'8bad8d66283f9b450822a2ff5edf61fe4c4d167aea08d3f2970fdd10d04ec1af',
 'config/door.yaml':'013bfff8ab3566f85e295300cce292a04a14988db563873cc455844879cca3f0',
 'config/p4_pull_60.yaml':'497ef32c1c02c166cc597a8d381f1c1cf377d5664e25d4ecf431af0692caf504',
 'config/p4_push.yaml':'e7ddfacaa53761ffd050fa8a23bf47624b4f0a2db5baf1e0edd895f7ce776b8d',
 'config/p6_pull.yaml':'9c14ee797e4fd4eff5cc3666bdc6d8cf352165a11be195bcd3f1b4f5d73f5b65',
 'config/p6_push.yaml':'d67f078677c3fa9be8827a53180af41c4fbed79d34fd6a31c15683680ca9b25f',
 'config/p5.yaml':'e10584364bc8d5bbdb4a4e1c35f784fef50a48796769f3309a775dab7b350abf'}
for path,expected in files.items():
    if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
        raise ValueError('Review input before changing frozen identity: '+path)
def cfg(k):
    return yaml.safe_load((ROOT/'config'/(k+'.yaml')).read_bytes())
mech=ET.parse(ROOT/'sim/scenes/assembly_preview.xml')
def vec(node,k):return np.fromstring(node.get(k),sep=' ')
def link(k):return mech.find(".//body[@name='"+k+"']")
base=vec(link('piper_base_link'),'pos')
links=[link('piper_link'+str(i)) for i in range(1,7)]
offset=np.array([vec(n,'pos') for n in links])
static=Rotation.from_quat([vec(n,'quat')[[1,2,3,0]] for n in links]).as_matrix()
limits=np.array([vec(n.find('joint'),'range') for n in links]).T
assert all(np.array_equal(vec(n.find('joint'),'axis'),[0,0,1]) for n in links)
tip=vec(link('piper_gripper_base'),'pos')+np.array(cfg('p4_push')['grasp_local_xyz_m'])
assert cfg('p4_push')['grasp_local_xyz_m']==cfg('p4_pull_60')['grasp_local_xyz_m']
door=cfg('door')
width=door['leaf']['width']
rx=door['leaf']['thickness']/2+door['handle']['stand_off']
ry=width-door['clearance']['single_free_edge']-door['handle']['offset_from_free_edge']
rho=np.hypot(rx,ry)
def settings(side):
    assert side in ('push','pull')
    c=cfg('p4_push' if side=='push' else 'p4_pull_60') | cfg('p5') | cfg('p6_pull')
    return c | (cfg('p6_push') if side=='push' else {})
def rz(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def target(c,a):
    x=rx if c['handle_site'].endswith('back_handle') else -rx
    axis=np.array([door['door_plane_x'],-width/2,c['door_handle_height_m']])
    p=axis+rz(a)@np.array([x,ry,0])
    yaw=np.deg2rad(c['tool_yaw_start_deg'])+c['tool_yaw_door_ratio']*a
    tool=rz(yaw)@Rotation.from_euler('y',90+c.get('tool_pitch_deg',0.),degrees=True).as_matrix()
    return p,tool
def arm(q):
    p=base.copy();R=np.eye(3)
    for i in range(6):
        p+=R@offset[i]
        R=R@static[i]@rz(q[i])
    return p+R@tip,R
def residual(q,p,R):
    x,A=arm(q)
    return np.r_[x-p, .15*Rotation.from_matrix(R.T@A).as_rotvec()]
def solve(seed,p,R):
    s=least_squares(residual,seed,args=(p,R),bounds=limits,
        xtol=1e-11,gtol=1e-11,ftol=1e-11,max_nfev=80)
    error=residual(s.x,p,R)
    return s.x,np.linalg.norm(error[:3]),np.linalg.norm(error[3:])/.15
def blend(s):
    return s**3*(10+s*(-15+6*s))
def body(s,c,travel,turn,lift,pitch):
    """Signed arc length [m], total turn [deg], heave [m] and pitch [deg].
    Planar arc enforces zero lateral velocity at the reference body center only.
    A bump in height/pitch vanishes at both endpoints.
    """
    b=blend(s);psi=c['base_yaw_rad'];a=np.deg2rad(turn)*b
    x=np.array(c['base_xyz_m'],float)
    x+=rz(psi+a/2)@np.array([travel*b*np.sinc(a/(2*np.pi)),0,0])
    bump=4*b*(1-b)
    x[2]+=lift*bump
    return x,rz(psi+a)@Rotation.from_euler('y',pitch*bump,degrees=True).as_matrix()
def geometry(side,goal,param,n=101):
    c=settings(side)
    seed=np.array(c['ik_seed_rad'])
    samples=[]
    for s in np.linspace(0,1,n):
        a=np.deg2rad(goal*s)
        x,B=body(s,c,*param)
        p,R=target(c,a)
        seed,pe,re=solve(seed,B.T@(p-x),B.T@R)
        margin=float(np.minimum(seed-limits[0],limits[1]-seed).min())
        samples.append((s,np.r_[x,Rotation.from_matrix(B).as_euler('xyz',degrees=True)],seed,pe,re,margin))
    valid=[v[3]<=1e-5 and v[4]<=1e-4 for v in samples]
    Q=np.array([v[2] for v in samples])
    worst=max(v[3] for v in samples)
    return dict(side=side,goal_deg=goal,parameters=param,points=n,within_pose=sum(map(int,valid)),
        first_miss_deg=next((round(v[0]*goal,4) for v,k in zip(samples,valid) if not k),None),
        max_position_residual_mm=float(1000*worst),max_rotation_residual_rad=float(max(v[4] for v in samples)),
        min_joint_margin_deg=float(np.rad2deg(min(v[5] for v in samples))),
        max_adjacent_joint_change_deg=float(np.rad2deg(np.max(abs(np.diff(Q,axis=0))))),
        angle_limited_joint_rate_rad_s_proxy=float(np.max(abs(np.diff(Q,axis=0)))*(n-1)*c['angle_rate_deg_s']/goal),
        knots=[dict(angle_deg=float(s*goal),xyz_rpy_deg=pose.tolist(),q_rad=q.tolist()) for s,pose,q,pe,re,m in samples[::(n-1)//4]])


def necessary():
    # Conservative reach. max |pitch|,|roll|, each bounded by the task tilt limit.
    c=settings('push')
    shoulder=base+offset[0]
    reach=np.linalg.norm(offset[1:],axis=1).sum()+np.linalg.norm(tip)
    planar=np.linalg.norm(shoulder[:2])+abs(shoulder[2])*np.sqrt(1-np.cos(np.deg2rad(c['tilt_limit_deg']))**4)
    radius=reach+planar+c['grasp_error_m']
    a=np.deg2rad(60-c['angle_tolerance_deg'])
    d=target(c,a)[0]-c['base_xyz_m']
    A=np.array([door['door_plane_x'],-width/2])-c['base_xyz_m'][:2]
    # d|h-b|²/dtheta = 2 A dot J r. Both A and J r are negative in x,y on [58,62].
    assert np.all(A<0) and rx*np.cos(a)-ry*np.sin(a)<0 and 62<90
    return {k:float(v) for k,v in dict(rho_m=rho,arm_upper_m=reach,shoulder_upper_m=planar,
         admissible_radius_m=radius,station_distance_at58_m=np.linalg.norm(d[:2]),
         cross_track_at58_m=abs((rz(-c['base_yaw_rad'])@d)[1]),
         minimum_distance_from_station_m=np.linalg.norm(d[:2])-radius,
         minimum_postgrasp_net_m=np.linalg.norm(d[:2])-radius-c['position_tol_m']).items()}

def audit_recordings(recorded):
    """Optional independent comparison to saved P6 site gaps. Never feeds trial states to IK."""
    vals={}
    for receipt in sorted((recorded/'receipts').glob('replay-*.json')):
        r=json.loads(receipt.read_bytes());c=settings('push' if r['task'].startswith('push') else 'pull')
        with np.load(recorded/'films'/(r['id']+'.npz'),allow_pickle=False) as z:
            x=z['sample']
        assert hashlib.sha256(x.tobytes()).hexdigest()==r['physical_sha']
        with np.load(recorded/'snapshots'/(r['id']+'.npz'),allow_pickle=False) as z:
            door_obs=z['door']
            assert hashlib.sha256(z['x'].tobytes()+door_obs.tobytes()).hexdigest()==r['trace_sha']
        end=next((round(t*500) for k,t in r['events'] if k=='open'),r['steps'])
        take=x[(x[:,0]>=r['opening'])&(x[:,0]<end)]
        dif=[]
        for frame in take:
            q=frame[1:33].astype(float)
            B=Rotation.from_quat(q[[4,5,6,3]]).as_matrix()
            tcp=q[:3]+B@arm(q[23:29])[0]
            k=int(frame[0])-r['opening']
            assert door_obs[k,0]==k
            dif.append(abs(1000*np.linalg.norm(tcp-target(c,q[-1])[0])-door_obs[k,4]))
        vals[r['id']]=[len(dif),float(max(dif))]
    assert len(vals)==6 and sum(v[0] for v in vals.values())==11652
    return vals

