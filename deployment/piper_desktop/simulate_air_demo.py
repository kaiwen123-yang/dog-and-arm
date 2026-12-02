"""Track the proposed hardware waypoints in a contact-free, finite-actuator tabletop simulation."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulate(scene, plan, initial, mode, output):
    m = mj.MjModel.from_xml_path(str(scene))
    if (m.nq, m.nv, m.nu, m.neq) != (8, 8, 7, 1) or not np.isclose(m.opt.timestep,.002):
        raise ValueError("Expected the contact-free fixed Piper model")
    names = [f"piper_joint{i}" for i in range(1,7)] + ["piper_gripper_joint1","piper_gripper_joint2"]
    qi = np.array([m.joint(n).qposadr.item() for n in names])
    vi = np.array([m.joint(n).dofadr.item() for n in names])
    aids = [m.actuator(n+"_motor").id for n in names[:7]]
    with np.load(plan, allow_pickle=False) as f:
        t, cmd, phase, labels = [f[k] for k in ("time_s","target7","phase_id","phase_names")]
    anchor = json.loads(initial.read_text())
    start = np.array([*anchor["joints_rad"],anchor["width_m"]])
    if (t.ndim != 1 or len(t)<2 or cmd.shape!=(len(t),7) or phase.shape!=t.shape or
            not np.allclose(t,np.arange(len(t))*.02,rtol=0,atol=1e-8) or not np.isfinite(cmd).all() or
            not np.allclose(start,cmd[0],rtol=0,atol=1e-7) or phase.min()<0 or phase.max()>=len(labels)):
        raise ValueError("Plan clock, shape, units or registered start invalid")
    bounds = m.jnt_range[[m.joint(n).id for n in names[:6]]]
    vel = np.diff(cmd,axis=0)/.02
    acc = np.diff(vel,axis=0)/.02
    max_vel = np.max(abs(vel),axis=0)
    max_acc = np.max(abs(acc),axis=0)
    criteria = dict(
        time_law=bool(np.all(max_vel <= np.r_[np.full(6,np.deg2rad(12)),.006]+1e-6)
                  and np.all(max_acc <= np.r_[np.full(6,np.deg2rad(24)),.015]+1e-6)),
        target_limits=bool(np.all(cmd[:,:6]>=bounds[:,0]-1e-8) and np.all(cmd[:,:6]<=bounds[:,1]+1e-8)),
        wrist=bool(np.max(abs(cmd[:,4]))<=np.deg2rad(65)+1e-8),
        width=bool(cmd[:,6].min()>=.015-1e-9 and cmd[:,6].max()<=.040+1e-9),
    )
    if not all(criteria.values()):
        raise ValueError(f"Plan outside registered targets: {criteria}")

    d = mj.MjData(m)
    d.qpos[qi] = np.r_[start[:6],start[6]/2,-start[6]/2]
    mj.mj_forward(m,d)
    site, table = m.site("p4_grasp").id, m.geom("desk_top").id
    base = m.body("piper_base_link").id
    geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] not in (0,base) and
             (m.geom_contype[i] or m.geom_conaffinity[i])]
    distal = [i for i in geoms if m.body(m.geom_bodyid[i]).name not in ("piper_link1","piper_link2")]
    if not geoms or not distal:
        raise ValueError("No moving collision geometry")
    n = len(t)
    states, velocities, tcp = np.empty((n,m.nq)),np.empty((n,m.nv)),np.empty((n,3))
    # Distance is checked on measured geometric states at 50 Hz; contacts and limits at 500 Hz.
    min_table, min_distal, min_camera = 2.,2.,2.
    first_bad = None
    force_samples = 0
    max_contact_force = 0.
    max_fraction = 0.
    min_joint_margin = np.inf
    actual_v = np.zeros(7)
    wrench = np.zeros(6)
    gain = m.actuator_gainprm[aids,0]
    force_limits = m.actuator_forcerange[aids,1]
    q_arm = qi[:6]
    output.mkdir(parents=True,exist_ok=True)
    if any((output/f).exists() for f in ("trajectory.npz","simulation.json")):
        raise FileExistsError("Select a fresh simulation output directory")

    for k in range(n):
        states[k],velocities[k] = d.qpos,d.qvel
        mj.mj_kinematics(m,d)
        tcp[k] = d.site_xpos[site]
        for g in geoms:
            gap = float(mj.mj_geomDistance(m,d,table,g,2.,None))
            min_table = min(min_table,gap)
            if g in distal:
                min_distal = min(min_distal,gap)
            if m.geom(g).name=="piper_camera_shell_collision":
                min_camera = min(min_camera,gap)
        if k == n-1:
            break
        for sub in range(10):
            target = cmd[k] + ((sub+1)/10)*(cmd[k+1]-cmd[k])
            physical = target.copy()
            physical[-1] *= .5
            d.ctrl[aids] = physical + d.qfrc_bias[vi[:7]]/gain
            mj.mj_step(m,d)
            arm = d.qpos[q_arm]
            min_joint_margin = min(min_joint_margin, float(np.min(arm-bounds[:,0])), float(np.min(bounds[:,1]-arm)))
            actual_v = np.maximum(actual_v,np.abs(np.r_[d.qvel[vi[:6]],d.qvel[vi[6]]-d.qvel[vi[7]]]))
            max_fraction = max(max_fraction,float(np.max(np.abs(d.actuator_force[aids])/force_limits)))
            for i, contact in enumerate(d.contact):
                if contact.efc_address < 0:
                    continue
                mj.mj_contactForce(m,d,i,wrench)
                if wrench[0] > .01:
                    force_samples += 1
                    max_contact_force = max(max_contact_force,float(wrench[0]))
                    if first_bad is None:
                        first_bad=dict(time_s=float(d.time),pair=[m.geom(int(g)).name for g in contact.geom],
                                       normal_N=float(wrench[0]))
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(d.warning.number):
                raise FloatingPointError(f"Nonfinite state or solver warning at {d.time:.3f}s")
    measured = np.c_[states[:,q_arm], states[:,qi[6]]-states[:,qi[7]]]
    err = np.max(np.abs(measured-cmd),axis=0)
    stopped = (np.max(abs(velocities[:,vi[:6]]),axis=1)<np.deg2rad(1)) & (
               abs(velocities[:,vi[6]]-velocities[:,vi[7]])<.001)
    last_moving = np.flatnonzero(~stopped)
    stopped_s = float(t[-1]-t[last_moving[-1]+1]) if last_moving.size and last_moving[-1]+1<n else (0. if last_moving.size else float(t[-1]))
    criteria.update(no_solved_contact=force_samples==0, model_joint_limits=min_joint_margin>=-1e-7,
                    tabletop_clearance=min_table>.010 and min_distal>.030 and min_camera>.030,
                    command_tracking=bool(np.max(err[:6])<np.deg2rad(1.25) and err[6]<.002),
                    terminal_tracking=bool(np.max(abs(measured[-1,:6]-cmd[-1,:6]))<np.deg2rad(1)
                                           and abs(measured[-1,-1]-cmd[-1,-1])<.001),
                    stopped=stopped_s>=.5)
    stages=[]
    bounds_k=np.r_[0,np.flatnonzero(np.diff(phase)!=0)+1,n]
    for a,b in zip(bounds_k[:-1],bounds_k[1:]):
        ix = slice(a,b)
        stages.append(dict(phase=str(labels[phase[a]]),start_s=float(t[a]),end_s=float(t[min(b,n-1)]),
                           tcp_travel_m=float(np.sum(np.linalg.norm(np.diff(tcp[a:min(b+1,n)],axis=0),axis=1))),
                           width_range_mm=(1000*np.array([measured[ix,-1].min(),measured[ix,-1].max()])).tolist()))
    path = output/"trajectory.npz"
    np.savez_compressed(path,time_s=t,qpos=states,qvel=velocities,tcp_world_m=tcp,phase_id=phase,phase_names=labels)
    result=dict(task="PiperH-Desk-Air-Demo-v1",mode=mode,success=all(criteria.values()),criteria=criteria,
                plan_sha256=sha(plan),initial_sha256=sha(initial),scene_sha256=sha(scene),trajectory_sha256=sha(path),
                host=platform.node(),mujoco=mj.__version__,dof=m.nv,actuators=m.nu,gravity=m.opt.gravity.tolist(),
                command_source="time-scaled kinematic demonstration, seven position targets, active simulation servo",
                table="level 1.72 m square top at the arm mounting plane; site objects and cable are not modeled",
                gravity_compensation="simulation bias in force-limited position servos only",
                real_commands_sent=0,duration_s=float(t[-1]),physics_steps=10*(n-1),period_s=.02,substep_s=.002,
                max_target_joint_speed_deg_s=np.rad2deg(max_vel[:6]).tolist(),max_target_width_speed_mm_s=max_vel[-1]*1000,
                max_target_joint_accel_deg_s2=np.rad2deg(max_acc[:6]).tolist(),max_target_width_accel_mm_s2=max_acc[-1]*1000,
                max_measured_speed_deg_s=np.rad2deg(actual_v[:6]).tolist(),max_measured_width_speed_mm_s=actual_v[-1]*1000,
                max_joint_tracking_error_deg=np.rad2deg(err[:6]).tolist(),max_width_tracking_error_mm=err[-1]*1000,
                joint_target_min_deg=np.rad2deg(cmd[:,:6].min(axis=0)).tolist(),
                joint_target_max_deg=np.rad2deg(cmd[:,:6].max(axis=0)).tolist(),
                width_target_range_mm=(1000*np.array([min(cmd[:,6]),max(cmd[:,6])])).tolist(),
                min_model_joint_margin_deg=float(np.rad2deg(min_joint_margin)),
                moving_geom_table_clearance_m=min_table,distal_table_clearance_m=min_distal,camera_table_clearance_m=min_camera,
                any_unexpected_contact=first_bad,contact_points_over_threshold=force_samples,
                peak_contact_normal_N=max_contact_force,max_fraction_actuator_effort=max_fraction,
                tcp_span_world_m=np.ptp(tcp,axis=0).tolist(),stopped_s=stopped_s,stages=stages)
    (output/"simulation.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("mode","success","criteria","duration_s","min_model_joint_margin_deg","moving_geom_table_clearance_m","any_unexpected_contact","max_joint_tracking_error_deg","stopped_s")}))
    return result["success"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("scene","plan","initial","output"):
        p.add_argument(a,type=Path)
    p.add_argument("--mode",choices=["short","full"],required=True)
    a=p.parse_args()
    raise SystemExit(0 if simulate(a.scene,a.plan,a.initial,a.mode,a.output) else 2)
