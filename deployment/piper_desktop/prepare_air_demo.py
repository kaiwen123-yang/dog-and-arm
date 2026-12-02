"""Make low-speed, no-door reference motions from measured simulated positions. No hardware I/O."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


DT = .02
READY = np.deg2rad([0,28,-48,0,12,0])
GAIN = np.array([.34,.44,.48,.42,.43,.40])
VMAX = np.r_[np.full(6,np.deg2rad(12)),.006]
AMAX = np.r_[np.full(6,np.deg2rad(24)),.015]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def smooth(u):
    return u**3*(10-15*u+6*u*u)


def bridge(a,b,seconds):
    u=np.linspace(0,1,round(seconds/DT)+1)[:,None]
    return a + smooth(u)*(b-a)


def shape(initial,source,flavor):
    q=source['qpos']
    phases=source['phase_names'][source['phase_id']]
    filt=gaussian_filter1d(q[:,1:7],5.,axis=0,mode='nearest')
    arm=READY+GAIN*(filt-filt[0])
    w=gaussian_filter1d(q[:,7]-q[:,8],4.,mode='nearest')
    jaw=.018+.020*np.clip((w-.022)/(.089-.022),0.,1.)
    # Remove the original initial jaw transient and the stationary gripper's
    # servo offset at the resets. Interior grasp/release widths follow measured fingers.
    for ph in ['open','close']:
        for stage,left,right in [('pregrasp',.034,.038),('approach_arm',.038,.038),
                                 ('retreat_arm',.038,.038),('post_release_hold',.038,.038),
                                 ('stow',.038,.034),('final',.034,.034)]:
            idx=np.flatnonzero(phases==f'{ph}/{stage}')
            jaw[idx]=bridge(np.array([left]),np.array([right]),(len(idx)-1)*DT)[:,0]
    adapted=np.column_stack((arm,jaw))
    blocks=[]
    def add(x,name,clock):
        x=np.atleast_2d(x)
        if len(x):
            blocks.append((x,np.repeat(name,len(x)),np.repeat(clock,len(x))))
    # Fixed end pads allow subsequent smoothing without moving the measured first state.
    add(np.tile(initial,(41,1)),'prepare',1.)
    add(bridge(initial,adapted[0],6.8)[1:],'prepare',1.)
    if flavor=='full':
        for name in source['phase_names']:
            ix=np.flatnonzero(phases==name)
            # Faster phase advance only for slow source motions; derivative-based lower
            # bounds below are applied independently to every integration interval.
            scale=.36 if name.endswith(('/open','/close')) else .55
            add(adapted[ix],str(name),scale)
        leave=adapted[-1]
    else:
        reach=np.flatnonzero(np.isin(phases,['open/pregrasp','open/approach_arm']))
        grip=np.flatnonzero(phases=='open/grasp')
        add(adapted[reach],'reach',.70)
        add(adapted[grip],'air_grasp',.80)
        at_grip=adapted[grip[-1]].copy()
        add(np.tile(at_grip,(41,1)),'air_grasp',1.)
        opened=at_grip.copy()
        opened[-1]=.038
        add(bridge(at_grip,opened,4.2)[1:],'release',1.)
        # Retract along the already reached free-space waypoints with the jaw open.
        # No state or pose from the opening arc enters the short clip.
        retreat=adapted[reach[::-1]].copy()
        retreat[:,-1]=opened[-1]
        add(bridge(opened,retreat[0],.8)[1:],'withdraw',1.)
        add(retreat,'withdraw',.75)
        leave=retreat[-1]
    # Return along the preparation corridor, with a mid-range jaw rather than the start over-width.
    parked=np.r_[initial[:6],.034]
    add(bridge(leave,parked,6.8)[1:],'park',1.)
    add(np.tile(parked,(121,1)),'stopped',1.)
    return tuple(np.concatenate(c) for c in zip(*blocks))


def retime(path,labels,nominal):
    # At each source interval use the slowest required axis, then spread nearby
    # slowdowns upstream so the clock enters high-curvature portions smoothly.
    speed=np.max(np.abs(np.diff(path,axis=0))/(DT*VMAX),axis=1)
    local=np.maximum(nominal[:-1],speed/.94)
    local=np.maximum(local,gaussian_filter1d(maximum_filter1d(local,size=13),3.))
    clock=np.r_[0.,np.cumsum(DT*local)]
    stretch=1.
    for _ in range(5):
        t=DT*np.arange(int(np.ceil(clock[-1]*stretch/DT))+1)
        source_t=t/stretch
        target=np.column_stack([np.interp(source_t,clock,a) for a in path.T])
        # Keep the smoothing width fixed in source-clock coordinates when checking a
        # slower candidate. This scales acceleration quadratically with playback time.
        target=gaussian_filter1d(target,8.*stretch,axis=0,mode='nearest')
        target[0]=path[0]
        target[-1]=path[-1]
        vel=np.diff(target,axis=0)/DT
        acc=np.diff(vel,axis=0)/DT
        ratio=max(np.max(abs(vel)/VMAX),np.sqrt(np.max(abs(acc)/AMAX)))
        if ratio<=1:
            which=np.maximum(np.searchsorted(clock,source_t,side='right')-1,0)
            return t,target,labels[which],np.max(abs(vel),axis=0),np.max(abs(acc),axis=0)
        stretch*=ratio*1.015
    raise ValueError('Time scaling did not meet all seven derivative limits')


def geometry(scene,targets,labels):
    model=mj.MjModel.from_xml_path(str(scene))
    data=mj.MjData(model)
    ji=[model.joint(f'piper_joint{i}') for i in range(1,7)]
    fi=[model.joint(f'piper_gripper_joint{i}').qposadr.item() for i in (1,2)]
    qi=[j.qposadr.item() for j in ji]
    limits=np.array([j.range for j in ji])
    lo,hi=targets[:,:6].min(axis=0),targets[:,:6].max(axis=0)
    if np.any(lo<limits[:,0]-1e-9) or np.any(hi>limits[:,1]+1e-9) or max(-lo[4],hi[4])>np.deg2rad(65):
        raise ValueError('Joint targets exceed registered geometric range')
    for i in range(model.ngeom):
        if model.geom(i).name.startswith('door_single_'):
            model.geom_contype[i]=model.geom_conaffinity[i]=0
    names=[model.geom(i).name for i in range(model.ngeom)]
    # Check exact lowest transformed mesh vertex against the whole nominal mounting plane.
    # Mesh coordinates are MuJoCo's compiled body-aligned mesh data, in metres.
    moving=[]
    for i,name in enumerate(names):
        if not name.startswith('piper_') or '_collision_' not in name or model.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:
            continue
        mesh=model.geom_dataid[i]
        adr,num=model.mesh_vertadr[mesh],model.mesh_vertnum[mesh]
        moving.append((i,name,model.mesh_vert[adr:adr+num].astype(float)))
    base_z=float(model.body('piper_base_link').pos[2])
    tcp=np.empty((len(targets),3))
    wrist=np.empty_like(tcp)
    trace=np.empty((len(targets),len(moving)))
    collisions=[]
    for k,tar in enumerate(targets):
        data.qpos[qi],data.qpos[fi]=tar[:6],[tar[6]/2,-tar[6]/2]
        mj.mj_forward(model,data)
        tcp[k]=data.site('p4_grasp').xpos
        wrist[k]=data.body('piper_gripper_base').xpos
        for j,(i,_,verts) in enumerate(moving):
            trace[k,j]=data.geom_xpos[i,2]-base_z+(verts@data.geom_xmat[i].reshape(3,3)[2]).min()
        for c in data.contact:
            a,b=[names[int(g)] for g in c.geom]
            if ('piper_' in a or 'piper_' in b) and not ('door_single_' in a or 'door_single_' in b) and c.dist<-.0001:
                if set([a,b])!={'desk_top','piper_base_link_collision_0'}:
                    collisions.append((int(k),a,b,float(c.dist)))
    minima={name:float(trace[:,i].min()) for i,(_,name,_) in enumerate(moving)}
    distal_min=min(val for name,val in minima.items() if name.startswith(('piper_link4','piper_link5','piper_link6','piper_gripper')))
    moving_min=min(val for name,val in minima.items() if not name.startswith(('piper_base','piper_link1_')))
    if collisions or distal_min<.060 or moving_min<.005:
        raise ValueError(f'Nominal fixture clearance failed: {collisions[:2]}, plane clearance by mesh {minima}')
    stages={}
    for name in dict.fromkeys(labels.tolist()):
        a,b=np.flatnonzero(labels==name)[[0,-1]]; curve=tcp[a:b+1]
        stages[name]=dict(first_frame=int(a),last_frame=int(b),duration_s=(int(b-a)+1)*DT,
                          tcp_displacement_m=(curve[-1]-curve[0]).tolist(),tcp_span_m=np.ptp(curve,axis=0).tolist())
    return dict(nominal_fixture_vertical_plane_z_m=base_z,minimum_vertex_height_above_mounting_plane_m=minima,
            distal_clearance_m=distal_min,moving_link2_and_distal_clearance_m=moving_min,
            unexpected_penetrations=len(collisions),tcp_world_xyz_span_m=np.ptp(tcp,axis=0).tolist(),
            tcp_min_z_above_mounting_plane_m=float(tcp[:,2].min()-base_z),wrist_min_z_above_mounting_plane_m=float(wrist[:,2].min()-base_z),
            physical_joint_min_rad=limits[:,0].tolist(),physical_joint_max_rad=limits[:,1].tolist(),
            achieved_joint_min_deg=np.rad2deg(lo).tolist(),achieved_joint_max_deg=np.rad2deg(hi).tolist(),stages=stages)


def prepare(scene,source_run,start_path,output):
    init=json.loads(start_path.read_text())
    initial=np.r_[init['joints_rad'],init['width_m']].astype(float)
    if initial.shape!=(7,) or not np.isfinite(initial).all() or not 0<=initial[-1]<=.10:
        raise ValueError('Expected a measured finite arm and full gripper width')
    if not json.loads((source_run/'judge.json').read_text())['success']:
        raise ValueError('Expected a verified source cycle')
    with np.load(source_run/'trajectory.npz') as f:
        source={k:f[k] for k in ('qpos','phase_names','phase_id','time_s')}
    if not np.allclose(np.diff(source['time_s']),DT,rtol=0,atol=1e-8):
        raise ValueError('Source decision clock discontinuity')
    output.mkdir(parents=True,exist_ok=True)
    for flavor in ('short','full'):
        if (output/flavor).exists():
            raise FileExistsError(output/flavor)
    with TemporaryDirectory(dir=output) as work:
        for flavor in ('short','full'):
            dest=Path(work)/flavor
            dest.mkdir()
            t,y,labels,vel,acc=retime(*shape(initial,source,flavor))
            names=np.array(list(dict.fromkeys(labels.tolist())))
            ids=np.array([np.flatnonzero(names==label)[0] for label in labels],dtype=np.int16)
            if not np.array_equal(y[0],initial) or not np.allclose(np.diff(y[-51:],axis=0),0.,rtol=0,atol=1e-12):
                raise ValueError('Measured start or final stationary dwell lost')
            motion=labels!='prepare'
            if y[motion,6].min()<.018-1e-9 or y[motion,6].max()>.038+1e-9:
                raise ValueError('Interior jaw trajectory outside 18–38 mm')
            metrics=geometry(scene,y,labels)
            np.savez(dest/'plan.npz',time_s=t,target7=y,phase_id=ids,phase_names=names)
            report=dict(version='PiperH-air-demo-v1',flavor=flavor,source_cycle_sha256=sha(source_run/'trajectory.npz'),
                initial_sha256=sha(start_path),fixture_sha256=sha(scene),plan_sha256=sha(dest/'plan.npz'),duration_s=float(t[-1]),
                samples=len(y),dt_s=DT,initial7=initial.tolist(),final7=y[-1].tolist(),
                measured_pose_only=True,source_joint_excursion_gains=GAIN.tolist(),nominal_ready_deg=np.rad2deg(READY).tolist(),
                velocity_limits_rad_s_and_m_s=VMAX.tolist(),acceleration_limits_rad_s2_and_m_s2=AMAX.tolist(),
                peak_joint_speed_deg_s=np.rad2deg(vel[:6]).tolist(),peak_joint_acceleration_deg_s2=np.rad2deg(acc[:6]).tolist(),
                peak_width_speed_mm_s=float(vel[-1]*1000),peak_width_acceleration_mm_s2=float(acc[-1]*1000),
                width_range_after_prepare_mm=(1000*np.array([np.min(y[motion,6]),np.max(y[motion,6])])).tolist(),
                start_width_outside_motion_band=bool(initial[-1]<.018 or initial[-1]>.038),
                geometry=metrics,scope='Offline position references and nominal mesh checks. Wrist camera, wires and actual fixtures are unmodeled.')
            (dest/'admission.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(flavor,len(y),t[-1],metrics['distal_clearance_m'],metrics['tcp_world_xyz_span_m'],flush=True)
        for flavor in ('short','full'):
            (Path(work)/flavor).rename(output/flavor)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','source_run','start_path','output'):
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
