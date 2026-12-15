"""Static geometric study. No simulator, training, or network calls.

Run beside baseline_geometry.py, baseline_screen.py and confirmation_design.json.
Pass a P6 source directory with prepared meshes, or --git REPO --wheels DIR.
The Git mode reads only the seven frozen model files and four local wheel meshes.
"""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.spatial.transform import Rotation

SOURCE = '377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'
HERE = Path(__file__).resolve().parent
FINAL = json.loads((HERE/'confirmation_design.json').read_bytes())['choices']
assert (FINAL['sync'], FINAL['cap'], FINAL['fade'], FINAL['end'],
        FINAL['gripfade'], FINAL['speed'], FINAL['extra']) == (1.35, 20, 19, 52, True, 3.6, .35)


@contextmanager
def model(args):
    if args.source:
        yield args.source
        return
    if not args.git or not args.wheels:
        raise ValueError("need a source tree, or --git and --wheels")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ['sim/scenes/assembly_preview.xml'] + [
            'config/'+k+'.yaml' for k in ('door','p4_pull_60','p4_push','p6_pull','p6_push','p5')]:
            p = root/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(subprocess.check_output(['git','-C',str(args.git),'show',SOURCE+':'+name],
                           env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0')))
        d = root/'assets/converted'
        d.mkdir(parents=True)
        for slot in ('FAR','FBL','RAR','RBL'):
            p = args.wheels/('m1_'+slot+'_FOOT_LINK.stl')
            (d/p.name).write_bytes(p.read_bytes())
        yield root


def load(root):
    global G, S
    sys.argv[1:] = [str(root)]
    import baseline_geometry as G
    import baseline_screen as S
    for i in range(4):
        S.wheel_bound(i)


def pose_jac(q):
    p = G.base.copy()
    R = np.eye(3)
    origins, axes = [], []
    for i in range(6):
        p += R @ G.offset[i]
        R = R @ G.static[i] @ G.rz(q[i])
        origins.append(p.copy())
        axes.append(R[:, 2])
    tip = p + R @ G.tip
    j = np.column_stack((np.cross(axes,tip-np.asarray(origins)), axes)).T
    return tip, R, j


def branch(q, p, R):
    # Continue the same IK branch beyond joint bounds to expose signed violations.
    for _ in range(16):
        pos, rot, jac = pose_jac(q)
        e = np.r_[p-pos, Rotation.from_matrix(R @ rot.T).as_rotvec()]
        if np.linalg.norm(e) < 1e-9:
            return q
        dq = np.linalg.solve(jac, e)
        q = q + dq / max(1., np.max(np.abs(dq))/.18)
    raise ValueError("continuation did not converge")


def ramp(x):
    return G.blend(min(1., max(0., x)))


def command(c, deg, retreat, extra, turn_gain=1.):
    # High branch after entry fade. No invented time history for the trigger.
    a = math.radians(deg)
    p, R = G.target(c,a)
    fade = (1-ramp((deg-19)/33))*(1-ramp((deg-32)/20))
    yaw = turn_gain*1.35*min(deg,20)*fade
    R = G.rz(math.radians(yaw)) @ R
    z = p[:2]-[1.5,-.425]
    p += .001*extra*ramp((deg-30)/7)*(1-ramp((deg-48)/8))*np.r_[-z[1],z[0],0.]/np.linalg.norm(z)
    if retreat:
        p += retreat*np.array([-.100,0,.040])
        R = G.rz(math.radians(-50*retreat)) @ R
    return p, R


def progress(s, law):
    if law == "quintic":
        return G.blend(s)
    # A raised-cosine speed ramp on the first and last 20% of the arc.
    a = .20
    if s > 1-a:
        return 1-progress(1-s, law)
    if s >= a:
        return (s-a/2)/(1-a)
    return (s-a/math.pi*math.sin(math.pi*s/a))/(2*(1-a))


def analyze(back_mm, turn, mirror=False, n=121, extra=0., shift=(0.,0.,0.), law="quintic", rate=3.6):
    c = G.settings('pull')
    c['base_xyz_m'] = (np.array(c['base_xyz_m'])+np.r_[shift[0]*.001,shift[1]*.001,0]).tolist()
    c['base_yaw_rad'] += math.radians(shift[2])
    sign = -1 if mirror else 1
    F = np.diag([1,sign,1])
    seed = np.asarray(c['ik_seed_rad'])*np.array([sign,1,1,sign,1,sign])
    steps = [(float(a),0.) for a in np.linspace(0,60,n)]
    steps += [(60.,float(x)) for x in np.linspace(0,1,41)[1:]]
    Q = []
    near = (math.inf,)
    post = (math.inf,)
    wheels = [S.data(i)[0] for i in range(4)]
    bounds = [S.wheel_bound(i) for i in range(4)]
    peak_error = 0.
    path=[]
    center=np.array(c['base_xyz_m'],float)
    early={}
    # For a pulse, rate is a prescribed angular sweep for geometric sensitivity.
    # It is not the measured door speed. No servo or contact simulation is used.
    def schedule(s):
        if law=='pulse':
            early=ramp(60*s/(7*rate))
            u=G.blend(s)+(1-G.blend(s))*.33*early
            yaw=early*(1-ramp((60*s-22)/26))
        else:
            u=yaw=progress(s,law)
        return u,math.radians(turn)*yaw
    for idx,(deg,retreat) in enumerate(steps):
        s = deg/60
        u,yaw_change=schedule(s)
        h,pitch = (.002,.15) if back_mm or turn else (0.,0.)
        if law == 'quintic':
            x,B = G.body(s,c,-back_mm*.001,sign*turn,h,pitch)
        elif law=='cosine':
            # The leg bump retains its original quintic angle clock.
            x,B = G.body(s,c,0.,0.,h,pitch)
            a=math.radians(sign*turn)*u
            x+=G.rz(c['base_yaw_rad']+a/2)@[-back_mm*.001*u*np.sinc(a/(2*math.pi)),0.,0.]
            B=G.rz(a)@B
        else:
            x,B=G.body(s,c,0.,0.,h,pitch)
            if idx:
                prev_u,prev_yaw=path[-1]
                center+=G.rz(c['base_yaw_rad']+sign*(yaw_change+prev_yaw)/2)@[-back_mm*.001*(u-prev_u),0.,0.]
            x[:2]=center[:2]
            B=G.rz(sign*yaw_change)@B
        p,R = command(c,deg,retreat,extra)
        p,R = F@B.T@(p-x), F@B.T@R@F
        if idx == 0:
            seed,pe,re = G.solve(seed,p,R)
            if pe>1e-5 or re>1e-4:
                raise ValueError('invalid starting pose')
        seed = branch(seed,p,R)
        Q.append(seed)
        check = G.residual(seed,p,R)
        peak_error=max(peak_error,float(np.linalg.norm(check)))
        if retreat:
            continue
        path.append((u,yaw_change))
        if abs(deg-12)<1e-9:
            # A unit tangent force at TCP gives a static J^T f load proxy.
            # The same direction with a 1-mm change at fixed tool rotation gives dq.
            vec=(G.target(c,math.radians(deg))[0]-[1.5,-.425,.85])[:2]
            tang=F@B.T@(np.r_[-vec[1],vec[0],0.]/np.linalg.norm(vec))
            J=pose_jac(seed)[2]
            early=dict(tangent_deg_per_mm=round(float(np.rad2deg(abs(
                    np.linalg.solve(J,np.r_[tang,0.,0.,0.])).max())*.001),5),
                peak_torque_per_N=round(float(abs(J[:3,:].T@tang).max()),6),
                yaw_deg=round(math.degrees(yaw_change),5))
        # Reflect the obstacles and base, retaining the actual four wheel offsets.
        yaw = G.rz(sign*c['base_yaw_rad']+yaw_change)[:2,:2]
        for name,cen,O,dim in S.obstacles(math.radians(deg)):
            for i,(w,bnd) in enumerate(zip(wheels,bounds)):
                ctr=F[:2,:2]@x[:2] + yaw@w[:2]
                d=S.separating_gap(ctr,yaw,bnd,F[:2,:2]@cen,F[:2,:2]@O,dim)
                v=(float(1000*d),S.legs[i],round(deg,3))
                if name=='panel':near=min(near,v)
                else:post=min(post,v)
    Q = np.array(Q)
    margins = np.rad2deg(np.minimum(Q-G.limits[0],G.limits[1]-Q))
    def smallest(a):
        i,j=np.unravel_index(np.argmin(a),a.shape)
        return [round(float(a[i,j]),4),int(j)+1,int(i)]
    d=np.diff(np.array([schedule(s) for s in np.linspace(0.,1.,6001)]),axis=0)*100*rate
    v=-back_mm*d[:,0]
    omega=d[:,1]
    speeds = [np.max(abs(v-omega*w[1]*1000)) for w in wheels]
    side = [np.max(abs(omega*w[0]*1000)) for w in wheels]
    assert peak_error < 1e-8
    return dict(back_mm=back_mm, yaw_deg=turn, mirror=mirror, extra_mm=extra,law=law,
        at12_back_mm=round(back_mm*schedule(.2)[0],4),at12=early,rate=rate,
        open_min_deg_joint_index=smallest(margins[:n]),
        exit_min_deg_joint_index=smallest(margins[n-1:]),
        angle_min_deg={str(a):round(float(margins[round(a*(n-1)/60)].min()),4)
                       for a in (0,12,20,31,37.5,40,45,50,55,60)},
        min_per_joint_deg=np.round(margins.min(axis=0),4).tolist(),
        max_open_rad_s=round(float(np.max(abs(np.diff(Q[:n],axis=0)))*(n-1)*rate/60),4),
        max_adjacent_deg=round(float(np.rad2deg(np.max(abs(np.diff(Q,axis=0))))),4),
        wheel_panel=[round(near[0],3),*near[1:]],wheel_post=[round(post[0],3),*post[1:]],
        v_mm_s=round(float(max(abs(v))),3),yaw_rad_s=round(float(max(abs(omega))),5),
        wheel_long_mm_s=round(float(max(speeds)),3),wheel_side_mm_s=round(float(max(side)),3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,nargs='?')
    parser.add_argument('--git',type=Path)
    parser.add_argument('--wheels',type=Path)
    parser.add_argument('--n',type=int,default=121)
    parser.add_argument('--case',nargs=2,type=float,action='append',metavar=('BACK_MM','YAW_DEG'))
    parser.add_argument('--mirror',action='store_true')
    parser.add_argument('--extra',type=float,choices=(0.,.35),default=0.)
    parser.add_argument('--law',choices=('quintic','cosine','pulse'),default='quintic')
    parser.add_argument('--rate',type=float,default=3.6)
    parser.add_argument('--shift',nargs=3,type=float,default=(0.,0.,0.))
    args=parser.parse_args()
    with model(args) as root:
        load(root)
        tests=args.case or [(0,0)]+[(b,t) for b in (60,100,140,180) for t in (-16,-8,0,8,16)]
        for back,turn in tests:
            row=analyze(back,turn,args.mirror,args.n,args.extra,args.shift,args.law,args.rate)
            print(json.dumps(row,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
