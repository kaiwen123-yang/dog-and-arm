"""Paired OBS intervention windows on original native, matched CPU and isolated Warp 3.17."""
from pathlib import Path
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scripts.mm07.common import ROOT,OLD,TASKS,REG,digest,now,read,write
from scripts.mm07 import budget
from learning.b0.physics import ActionMap
from p6_contacts import ContactMeter
D=ROOT/"L6"
STATE=("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","userdata")
WENV="/root/autodl-tmp/mm05-20261202/F/warp-env/bin/python"
def xml(side):
    tree=ET.parse(OLD/"B/native-models"/(side+".xml"));doc=tree.getroot()
    for node in doc.findall(".//mesh"):
        node.set("file",str((OLD.parent/"dog-and-arm-mm06-obs"/"sim/scenes"/node.get("file")).resolve(strict=True)))
    asset=doc.find("asset")
    ET.SubElement(asset,"texture",dict(name="obs_floor",type="2d",builtin="checker",width="64",height="64",rgb1=".65 .65 .65",rgb2=".75 .75 .75"))
    ET.SubElement(asset,"material",dict(name="obs_floor_mat",texture="obs_floor",texrepeat="8 8",texuniform="true",reflectance="0"))
    doc.find(".//geom[@name='preview_floor']").set("material","obs_floor_mat")
    return ET.tostring(doc,encoding="unicode")

def prepare():
    from scripts.mm07.snapshots import read_state
    from scripts.multimodal.obs_native import prepare_plant
    from scripts.multimodal.correction_teacher import restore_physics
    D.mkdir(exist_ok=True);files=[]
    for task,(side,goal) in enumerate(TASKS):
        model=prepare_plant(ROOT,side,goal);a=ActionMap(model)
        ep=ROOT/f"runs/L1/b00/{task:04}/episode";ctrl=np.load(ep/"applied_ctrl.npy",mmap_mode="r")
        for phase in (1,2,3,4,5,6,7,10):
            path=ep.parent/f"stage-{phase:02}.pkl.zst";s=read_state(path)["native"];i=s["world"]["tick"];n=25 if 3<=phase<=6 else 50
            x=restore_physics(model,s["physics"]);dest=D/f"input-{task}-{phase}.npz"
            if not dest.exists():
                np.savez(dest,**{k:getattr(x,k) for k in STATE},time=x.time,bias=x.qfrc_bias,control=ctrl[i:i+n].copy(),
                    actuator_ids=a.actuator_ids,source=str(path),source_sha=digest(path),side=side,goal=goal,phase=phase,
                    body_mass=model.body_mass,jnt_range=model.jnt_range,friction=model.geom_friction,dt=model.opt.timestep)
            files.append(str(dest))
    write(D/"inputs.json",dict(windows=files,source="paid new MM07 solver and original time-varying servo controls",n=32))
def traj_cpu(which):
    if (which=="native")!=(mj.__version__=="3.3.0"):raise ValueError(mj.__version__)
    for p in read(D/"inputs.json")["windows"]:
        ar=np.load(p);dest=D/(Path(p).stem+"-"+which+".npz")
        if dest.exists():continue
        side=str(ar["side"]);model=mj.MjModel.from_binary_path(str(ROOT/f"B/native-models/{side}.mjb")) if which=="native" else mj.MjModel.from_xml_string(xml(side))
        for k in ("body_mass","jnt_range","geom_friction"):
            aa=ar["friction" if k=="geom_friction" else k]
            if not np.allclose(getattr(model,k),aa,rtol=1e-7,atol=1e-9):raise ValueError("CPU model mismatch: "+k)
        data=mj.MjData(model);data.time=float(ar["time"])
        for k in STATE:
            v=getattr(data,k)
            if v.size:v[:]=ar[k]
        mj.mj_forward(model,data);data.qacc_warmstart[:]=ar["qacc_warmstart"];data.qfrc_bias[:]=ar["bias"]
        meter=ContactMeter(model,"preview_floor","front" if side=="pull" else "back")
        cmds=ar["control"].reshape(-1,23);indices=ar["actuator_ids"];site=model.site("p4_grasp").id;rows=[]
        tx=budget.begin(dest.stem,"warp_cpu_pairing");room=budget.reserve(tx,len(ar["control"]))
        if room<len(ar["control"]):budget.close(tx,0,0,"rejected","window exceeds available allowance");return
        try:
            for vals in cmds:
                data.ctrl[indices]=vals;mj.mj_step(model,data);c=meter.measure(data,wheel_slip=False)
                rows.append([*data.qpos[:7],*data.site_xpos[site],np.linalg.norm(c.door_force),bool(c.unexpected)])
            np.savez(dest,rows=np.array(rows),overflow=bool(data.warning.number.any()))
            budget.close(tx,len(ar["control"]),len(rows),"done",str(dest),True)
        except BaseException as e:
            budget.close(tx,(len(rows)+9)//10,len(rows),"failed",repr(e));raise
def gpu():
    import torch,warp as wp,mujoco_warp as mw
    from importlib.metadata import version
    assert [version(k) for k in ("mujoco","mujoco-warp","warp-lang")]==["3.17.0","3.17.0","1.20.0"]
    wp.config.kernel_cache_dir=str(D/"warp-cache");wp.init();stream=wp.Stream("cuda:0")
    wp.set_stream(stream);torch.cuda.set_stream(wp.stream_to_torch(stream))
    for task,(side,goal) in enumerate(TASKS):
        model=mj.MjModel.from_xml_string(xml(side));gpu_model=mw.put_model(model);site=model.site("p4_grasp").id
        meter=ContactMeter(model,"preview_floor","front" if side=="pull" else "back")
        robot=torch.tensor(meter.robot,device="cuda");door=torch.tensor(meter.is_door,device="cuda")
        valid_finger=torch.zeros(model.ngeom,dtype=torch.bool,device="cuda")
        for k,body in enumerate(model.geom_bodyid):
            if body in meter.fingers:valid_finger[k]=True
        for phases in ((1,2,7,10),(3,4,5,6)):
            inputs=[D/f"input-{task}-{ph}.npz" for ph in phases];outputs=[D/(p.stem+"-gpu.npz") for p in inputs]
            if all(p.is_file() for p in outputs):continue
            ar=[np.load(p) for p in inputs];count=len(ar);n=len(ar[0]["control"]);steps=n*10
            gd=mw.make_data(model,nworld=count,nconmax=192,njmax=640)
            for k in (*STATE,"time"):
                vals=np.stack([a[k] for a in ar])
                if vals.size:
                    v=wp.to_torch(getattr(gd,k));v.copy_(torch.tensor(vals,device="cuda",dtype=v.dtype).reshape_as(v))
            mw.forward(gpu_model,gd)
            for name,field in (("qacc_warmstart","qacc_warmstart"),("qfrc_bias","bias")):
                v=wp.to_torch(getattr(gd,name));v.copy_(torch.tensor(np.stack([a[field] for a in ar]),device="cuda",dtype=v.dtype))
            iv=torch.tensor(np.array(ar[0]["actuator_ids"]),device="cuda",dtype=torch.long)
            cmd=torch.tensor(np.stack([a["control"].reshape(-1,23) for a in ar]),device="cuda")
            ids=wp.array(np.arange(gd.naconmax,dtype=np.int32),dtype=wp.int32,device="cuda")
            forces=wp.zeros(gd.naconmax,dtype=wp.spatial_vector,device="cuda")
            control=wp.to_torch(gd.ctrl)
            with wp.ScopedStream(stream):
                with wp.ScopedCapture() as graph:
                    mw.step(gpu_model,gd);mw.contact_force(gpu_model,gd,ids,True,forces)
            # Read summaries on device at every solver step. Only the retained window leaves the GPU.
            trace=torch.zeros((count,steps,12),device="cuda");overflow=torch.zeros(count,dtype=torch.int32,device="cuda")
            num=torch.arange(gd.naconmax,device="cuda");tx=budget.begin(f"warp/{task}/{phases[0]}","warp_gpu")
            bound=n*count;room=budget.reserve(tx,bound)
            if room<bound:budget.close(tx,0,0,"rejected","insufficient complete-window capacity");return
            completed=0
            try:
                start=time.monotonic()
                for t in range(steps):
                    control[:,iv]=cmd[:,t];wp.capture_launch(graph.graph,stream=stream)
                    geom=wp.to_torch(gd.contact.geom).long().clamp(0,model.ngeom-1);g1,g2=geom[:,0],geom[:,1]
                    world=wp.to_torch(gd.contact.worldid).long().clamp(0,count-1)
                    mask=num<wp.to_torch(gd.nacon).reshape(-1)[0]
                    f=wp.to_torch(forces)[:,:3];r1=robot[g1]&door[g2];r2=robot[g2]&door[g1]
                    net=torch.zeros((count,3),device="cuda").index_add_(0,world,f*((r2.int()-r1.int())*mask)[:,None])
                    good=(valid_finger[g1]&(g2==meter.rod))|(valid_finger[g2]&(g1==meter.rod))
                    bad=(mask&(r1|r2)&~good&(f.norm(dim=1)>.01)).int()
                    unexpected=torch.zeros(count,dtype=torch.int32,device="cuda").index_add_(0,world,bad)>0
                    trace[:,t]=torch.cat((wp.to_torch(gd.qpos)[:,:7],wp.to_torch(gd.site_xpos)[:,site],net.norm(dim=1)[:,None],unexpected[:,None]),dim=1)
                    overflow|=wp.to_torch(gd.overflow).reshape(count).int()&int(mw.OverflowType.ALL & ~(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS))
                    completed=t+1
                result=trace.cpu().numpy();flags=overflow.cpu().numpy();seconds=time.monotonic()-start
                for i,out in enumerate(outputs):np.savez(out,rows=result[i],overflow=int(flags[i]),batch=count,seconds=seconds)
                budget.close(tx,bound,steps*count,"done","registered GPU trace",True)
            except BaseException as e:
                budget.close(tx,count*((completed+9)//10),count*completed,"failed",repr(e),False,min(count,bound-count*((completed+9)//10)));raise

def compare():
    def yaw(a):
        w,x,y,z=a.T
        return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    rows=[]
    for p in read(D/"inputs.json")["windows"]:
        src=np.load(p);x={}
        for k in ("native","matched","gpu"):x[k]=np.load(D/(Path(p).stem+"-"+k+".npz"))
        contact=int(src["phase"]) in (3,4,5,6)
        for a,b in (("native","matched"),("matched","gpu"),("native","gpu")):
            aa,bb=x[a]["rows"],x[b]["rows"]
            root=np.quantile(np.linalg.norm(aa[:,:3]-bb[:,:3],axis=1),.95);ang=yaw(aa[:,3:7])-yaw(bb[:,3:7])
            yaw95=np.quantile(abs(np.rad2deg(np.arctan2(np.sin(ang),np.cos(ang)))),.95);tcp=np.quantile(np.linalg.norm(aa[:,7:10]-bb[:,7:10],axis=1),.95)
            force=abs(aa[:,10].max()-bb[:,10].max());imp=abs(aa[:,10].sum()-bb[:,10].sum())*.002;ref=.002*aa[:,10].sum()
            valid=not bool(x[b]["overflow"]) and not bool(np.any((bb[:,11]>0)&(aa[:,11]==0)))
            ok=(tcp<=.002 and force<=.5 and imp<=(.01 if ref<.1 else .1*ref)) if contact else (root<=.001 and yaw95<=.1 and tcp<=.002)
            rows.append(dict(source=p,pair=a+"-"+b,contact_window=contact,root_p95_m=root,yaw_p95_deg=yaw95,tcp_p95_m=tcp,peak_force_delta_N=force,
                impulse_delta_Ns=imp,native_reference_impulse_Ns=ref,capacity_and_no_new_illegal=valid,passed=bool(ok and valid)))
    qualified=all(x["passed"] for x in rows)
    write(D/"windows.json",dict(at=now(),distinct_windows=32,comparisons=rows,short_windows_passed=qualified,
       full_task_backend_admitted=False,teacher_closed_loop=None,scope="native formal only until all 32 windows and 32 complete teacher cases pass"))
def run():
    if not (D/"inputs.json").exists():prepare()
    traj_cpu("native")
    for stage in ("matched","gpu"):
        subprocess.run([WENV,"-u","-m","scripts.mm07.warp",stage],check=True)
    compare()
if __name__=="__main__":
    if len(sys.argv)==1:run()
    elif sys.argv[1]=="matched":traj_cpu("matched")
    else:gpu()
