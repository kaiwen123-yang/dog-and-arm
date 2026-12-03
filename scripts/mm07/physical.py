"""Training/calibration-only capture regions and 500-Hz contact decomposition on the passive door."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scripts.mm07.common import ROOT,REG,TASKS,digest,draw,now,read,signature,write
from scripts.mm07.native import run,clock_only
from scripts.mm07 import budget
from scripts.multimodal.obs_native import World
from scripts.mm07.snapshots import read_state as read_snapshot

P=ROOT/"development_criterion"
class Loads:
    def __init__(self,w,dest,spec):
        self.rows=[];self.dest=dest;self.w=w
        original=w.j.observe;hinge=w.m.joint("door_single_hinge").id
        def measure(d,q,v,*args,**kw):
            stage=w.j.i
            c=original(d,q,v,*args,**kw);force=np.zeros(3);tau=0.;peak=0.;frame=0.;rad=0.;tan=0.;vertical=0.
            axis=d.xaxis[hinge];center=d.xanchor[hinge]
            for ci,ct in enumerate(d.contact):
                a,b=map(int,ct.geom);ga,gb=w.m.geom(a).name or "",w.m.geom(b).name or ""
                if not ((ga.startswith("door_single_") and w.j.meter.robot[b]) or (gb.startswith("door_single_") and w.j.meter.robot[a])):continue
                wrench=np.zeros(6);mj.mj_contactForce(w.m,d,ci,wrench)
                f,moment=wrench.reshape(2,3)@ct.frame.reshape(3,3)
                if ga.startswith("door_single_"):f=-f;moment=-moment;door=a
                else:door=b
                length=float(np.linalg.norm(f));peak=max(peak,length)
                if w.m.body_rootid[w.m.geom_bodyid[door]]!=w.m.jnt_bodyid[hinge]:
                    frame+=length;continue
                arm=ct.pos-center;lever=arm-axis*(arm@axis);unit=lever/max(1e-12,np.linalg.norm(lever))
                tau+=float(axis@(np.cross(arm,f)+moment));force+=f;rad+=float(f@unit);tan+=float(f@np.cross(axis,unit));vertical+=float(f@axis)
            omega=float(v[w.j.hinge.dofadr.item()]);net=float(np.linalg.norm(c.door_force))
            self.rows.append([d.time,stage,net,c.force_norm_sum,peak,*c.finger_normal,tau,rad,tan,vertical,frame,omega,tau*omega,
                    float(min(c.normal)),float(np.max(np.abs(d.actuator_force)/np.maximum(1e-9,w.m.actuator_forcerange[:,1]))),w.j.last["tcp_handle_m"]])
            return c
        w.j.observe=measure
    def finish(self):
        x=np.asarray(self.rows);np.save(self.dest/"loads-500Hz.npy",x)
        selected=np.isin(x[:,1],[4,5]);net=x[:,2]
        return dict(fields=["t","phase","formal_net_N","point_norm_sum_N","max_point_N","finger1_N","finger2_N","hinge_tau_Nm",
            "radial_N","tangential_N","vertical_N","stationary_frame_sum_N","hinge_velocity_rad_s","hinge_power_W","min_wheel_N",
            "max_actuator_utilization","TCP_error_m"],rows=len(x),all_peak_N=float(max(net)),open_hold_peak_N=float(max(net[selected])) if any(selected) else None,
            open_hold_over6_s=float(.002*np.sum(net[selected]>6)),impulse_Ns=float(.002*sum(net)),mechanical_work_J=float(.002*sum(x[:,13])),
            rms_N=float(np.mean(net**2)**.5),engineering_target_N=5.,hardware_rating_N=None)

def parent(task):
    dr=draw("calibration",30000+task)
    spec=dict(id=f"L5/entry/{task:04}",draw=dr,role="physical_criterion_and_contact",controller="teacher",snapshots=[2],end_phase=3)
    dest=ROOT/"runs"/spec["id"];r=run(spec,dest);path=dest/"stage-02.pkl.zst"
    if r["ordered_event_count"]<2 or not path.exists():raise ValueError("No measured stable calibration entry")
    return path,dr

def perturb(w,dx,dy,yaw):
    d=w.d;d.qpos[:2]+=[dx,dy];rot=Rotation.from_quat(d.qpos[[4,5,6,3]])
    v=(Rotation.from_euler("z",yaw,degrees=True)*rot).as_quat()
    d.qpos[3:7]=v[[3,0,1,2]];mj.mj_forward(w.m,d)
    return d

def static(task):
    path,dr=parent(task);w=World(ROOT,dr);clock_only(w);s=read_snapshot(path)["native"];w.restore(s,True)
    rng=np.random.default_rng([REG["split_rng_roots"]["calibration"],task,55])
    offsets=np.vstack((np.zeros(3),rng.uniform([-0.04,-.04,-4],[.04,.04,4],(255,3))))
    static_rows=[];arm=w.teacher.arm;ik=arm.ik;src=w.d.qpos.copy()
    for i,(dx,dy,yaw) in enumerate(offsets):
        w.d.qpos[:]=src;d=perturb(w,dx,dy,yaw);arm.ik.d.qpos[:]=d.qpos
        seed=np.array(w.cfg["ik_seed_rad"]);q0=d.qpos[ik.q].copy();worst=[0.,0.];joint=100.;bad_contact=False;support=True;prior=None
        for angle,gap in [(0.,w.cfg["pregrasp_distance_m"]),(0.,0.)]+[(v,0.) for v in np.linspace(0,dr["goal"],9)[1:]]:
            d.qpos[arm.hinge_q]=np.deg2rad(angle);mj.mj_kinematics(w.m,d)
            pos,orientation=arm._tool_pose(d,angle,gap);ik.d.qpos[:]=d.qpos;q,err,re=ik.solve(pos,orientation,seed,iterations=45)
            worst=np.maximum(worst,[err,re]);joint=min(joint,float(np.min(np.minimum(q-ik.bounds[:,0],ik.bounds[:,1]-q))))
            if err>.002 or re>.02 or joint<.001:break
            for u in np.linspace(0.,1.,5):
                ik.d.qpos[ik.q]=(q0 if prior is None else prior)*(1-u)+q*u
                mj.mj_forward(w.m,ik.d);ground=set()
                for con in ik.d.contact:
                    a,b=map(int,con.geom);names=(w.m.geom(a).name or "",w.m.geom(b).name or "")
                    if any("preview_floor" in k for k in names):ground.add(int(w.m.geom_bodyid[b if "preview_floor" in names[0] else a]))
                    if con.dist<-.0005 and any("door_single_" in k for k in names) and any("frame" in k or "panel" in k for k in names) and (w.j.meter.robot[a] or w.j.meter.robot[b]):bad_contact=True
                support &= set(w.j.meter.wheels).issubset(ground)
            if bad_contact:break
            prior=q;seed=q
        static_rows.append(dict(i=i,offset=[dx,dy,yaw],ok=bool(max(worst[0]/.002,worst[1]/.02)<=1 and joint>=.001 and support and not bad_contact),
            IK_errors=np.asarray(worst),min_joint_margin=joint,frame_collision=bad_contact,support_geometry=bool(support)))
    w.close();write(P/f"{task}/static.json",dict(rows=static_rows,parent=str(path),draw=dr,initial_arm=q0,kinematic_only=True))

def dynamic(task,index,row,role):
    path=P/f"{task}/{role}/{index:03}.json"
    if path.exists():return read(path)
    static_info=read(P/f"{task}/static.json");dr=static_info["draw"];w=World(ROOT,dr);clock_only(w)
    s=read_snapshot(static_info["parent"])["native"];o=w.restore(s,True);d=perturb(w,*row["offset"])
    # New calibration-only origin, with an explicitly re-locked P6 station and separate internal scoring.
    station=d.qpos[:2].copy();yaw=float(np.arctan2(d.xmat[w.m.body("m1_base_link").id][3],d.xmat[w.m.body("m1_base_link").id][0]))
    w.teacher.station=station.copy();w.teacher.ref_xy=station.copy();w.teacher.yaw=yaw;w.teacher.ref_yaw=yaw;w.j.station=station.copy();w.j.yaw=yaw
    orig=w.tick;steps=w.j.steps;a=budget.begin(f"L5/calibration/{task}/{role}/{index}","physical_criterion_and_contact")
    paid=sub=room=0;active=False;qstates=[];peak=0.
    try:
        while not o["done"] and w.j.i<6:
            if not room:room=budget.reserve(a,128,paid,sub);paid=sub=0
            if not room:break
            before=w.j.steps;active=True;cmd=o["expert"].copy();cmd[:2]=0.
            o=w.step(cmd,source="teacher");active=False;paid+=1;sub+=w.j.steps-before;room-=1
            if w.tick%5==0:qstates.append([w.j.i,float(d.qpos[w.j.hinge.qposadr.item()]),*d.qpos[w.j.arm_q]])
            peak=max(peak,w.j.peak_force)
        result=dict(index=index,candidate=row["i"],offset=row["offset"],split=role,local_success=w.j.i>=6 and not w.j.failure,
          source=static_info["parent"],origin="calibration_only_relocked_station_suffix",static_ok=row["ok"],failure=w.j.failure,events=w.j.events,
          scored_from_original_frame0=False,physical_decisions=w.tick-orig,solved_substeps=w.j.steps-steps,peak_net_N=peak,observed_condition_samples=qstates)
        write(path,result);budget.close(a,paid,sub,"done",str(path),True)
        return result
    except BaseException as exc:budget.close(a,paid,sub,"failed",repr(exc),False,int(active));raise
    finally:w.close()

def calibrate(task):
    task=int(task)
    if not (P/f"{task}/static.json").exists():static(task)
    rows=read(P/f"{task}/static.json")["rows"];ok=[r for r in rows if r["ok"]]
    # Withhold a fixed disjoint subset of static proposals before any dynamic result is used.
    rng=np.random.default_rng([REG["split_rng_roots"]["calibration"],task,67]);order=rng.permutation(len(ok))
    val=[ok[i] for i in order[:min(32,len(ok)//3)]];train=[ok[i] for i in order[len(val):][:64]]
    train.sort(key=lambda r:np.linalg.norm(np.array(r["offset"])/[.04,.04,4]))
    attempts=[dynamic(task,i,row,"fit") for i,row in enumerate(train)]
    tests=[dynamic(task,i,row,"validation") for i,row in enumerate(val)]
    # A validated discrete inner region. Each retained cell must connect to the nominal component;
    # validation can remove a neighbourhood, never enlarge the fit region.
    unit=np.array([.01,.01,1.]);dist=lambda a,b:np.linalg.norm((np.array(a)-b)/unit)
    fit=[r for r in attempts if r["local_success"]];keep=[]
    if fit:
        start=min(fit,key=lambda r:dist(r["offset"],np.zeros(3)))
        if dist(start["offset"],np.zeros(3))<=1.5:
            keep=[start]
            for _ in range(len(fit)):
                more=[r for r in fit if r not in keep and any(dist(r["offset"],p["offset"])<=2 for p in keep)]
                if not more:break
                keep.extend(more)
    valid=[x for x in tests if x["local_success"]];bad=[x for x in tests if not x["local_success"]]
    inner=[x for x in keep if any(dist(x["offset"],v["offset"])<=1.5 for v in valid) and not any(dist(x["offset"],v["offset"])<=2 for v in bad)]
    write(P/f"{task}/domain.json",dict(task=TASKS[task],fit_attempts=len(train),validation_attempts=len(tests),validated_cells=[x["candidate"] for x in inner],
      points=[dict(offset=x["offset"],samples=x["observed_condition_samples"]) for x in inner],status="validated_discrete" if inner else "unknown",
      cell_scale_m_m_deg=unit,contains_continuous_proof=False,static_candidates=256,hardware_rating=None))
    if all((P/f"{i}/domain.json").exists() for i in range(4)):
        domains=[read(P/f"{i}/domain.json") for i in range(4)]
        write(P/"criterion.json",dict(sha=signature(domains),domains=[str(P/f"{i}/domain.json") for i in range(4)],frozen=True,
          formal_judge=REG["formal"]["judge_sha256"],functional_scope="only validated pose, angle and arm-state cells; unobserved or no cells = unknown",
          observable_domain=None,observable_reason="requires independent estimator and latency bounds",at=now()))
if __name__=="__main__":
    import sys
    calibrate(int(sys.argv[1]))
