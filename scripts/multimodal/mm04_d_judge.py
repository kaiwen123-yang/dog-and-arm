"""Opt-in D training judge. The existing DoorTaskJudge owns every event and failure."""
from copy import copy,deepcopy
import ctypes as ct
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import time

import mujoco as mj
import numpy as np
from learning.multimodal.judge import DoorTaskJudge
from scripts.multimodal.mm02_physics import JUDGE_DYNAMIC
from scripts.multimodal.mm03_launch import now,write

SOURCE=Path(__file__).with_name("native")/"mm04_d_judge.c"


@lru_cache(maxsize=1)
def version():
    from learning.multimodal import judge
    return hashlib.sha256(b"".join(p.read_bytes() for p in
        (Path(__file__),SOURCE,Path(judge.__file__)))+mj.__version__.encode()+np.__version__.encode()).hexdigest()[:20]


@lru_cache(maxsize=2)
def native(root):
    folder=root/"D/judge-performance"/version()
    folder.mkdir(parents=True,exist_ok=True)
    so=folder/"approach.so"
    home=Path(mj.__file__).parent
    with (folder/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.is_file():
            tmp=so.with_suffix(f".{os.getpid()}.part")
            subprocess.run(["cc","-std=c11","-O2","-fPIC","-shared","-fno-fast-math","-ffp-contract=off",
                "-Wall","-Wextra","-Werror",f"-I{home/'include'}",str(SOURCE),str(home/"libmujoco.so.3.3.0"),
                f"-Wl,-rpath,{home}","-o",str(tmp)],check=True)
            tmp.replace(so)
    lib=ct.CDLL(str(so))
    if lib.mm04_d_judge_abi()!=mj.mj_version() or mj.__version__!="3.3.0":
        raise RuntimeError("MM04 D judge requires the native MuJoCo 3.3.0 ABI")
    f=lib.mm04_d_safe
    f.argtypes=[ct.c_void_p]*7+[ct.c_double]*2
    f.restype=ct.c_int
    return f


def incoming(j,d,contact,return_wheel_slip):
    if contact is not None: return contact
    if return_wheel_slip or j.phase in ("grasp","open","hold","release"): return j.meter.measure(d)
    return j.meter.measure(d,wheel_slip=False)


class Approach:
    def __init__(self,j,root):
        self.j=j
        self.fn=native(root)
        self.model_ptr=j.meter.model._address
        self.arm=np.asarray(j.arm_q,dtype=np.int32)
        self.limits=np.ascontiguousarray(j.ranges,dtype=np.float64)
        self.effort=np.ascontiguousarray(j.effort,dtype=np.float64)
        self.hinge=int(j.hinge.qposadr.item())
        self.fast_steps=0

    def observe(self,d,q,v,c):
        j=self.j
        def original():
            return DoorTaskJudge.observe(j,d,q,v,contact=c)
        cfg=j.cfg
        if (j.i!=0 or j.failure is not None or c.unexpected or c.both or c.force_norm_sum!=0.
                or np.any(c.finger_normal) or np.any(c.door_force)):
            return original()
        station=np.linalg.norm(q[:2]-j.station)
        # The original approach predicate needs BOTH station/heading alignment.
        # Exactly matched Python comparisons decide whenever it might be met.
        if not station>max(.010,cfg["position_tol_m"])+1.e-12: return original()
        steps=j.steps+1
        unloaded=0 if c.supported.all() else j.unloaded+1
        if (unloaded*j.dt>=cfg["unloaded_limit_s"]-1.e-12 or
                (steps-j.phase_start)*j.dt>=j.timeouts["approach_base"]-1.e-12):
            return original()
        rotation=j.rotation
        mj.mju_quat2Mat(rotation,q[3:7])
        mat=rotation.reshape(3,3)
        tilt=np.rad2deg(max(abs(np.arctan2(mat[2,1],mat[2,2])),abs(np.arcsin(np.clip(-mat[2,0],-1,1)))))
        if not tilt<cfg["tilt_limit_deg"]-1.e-10: return original()
        saturated=np.empty_like(j.saturated)
        if not self.fn(self.model_ptr,d._address,self.effort.ctypes.data,self.arm.ctypes.data,
                       self.limits.ctypes.data,j.saturated.ctypes.data,saturated.ctypes.data,
                       j.dt,cfg["sat_limit_s"]):
            return original()
        # The original NumPy operations, array directions and scalar order also
        # produce the public diagnostic values, including their least bits.
        yaw=np.arctan2(mat[1,0],mat[0,0])
        heading=abs(np.rad2deg(np.arctan2(np.sin(yaw-j.yaw),np.cos(yaw-j.yaw))))
        park=np.linalg.norm(q[:2]-j.parking)
        tcp=np.linalg.norm(d.site_xpos[j.tcp]-d.site_xpos[j.handle])
        speed=np.linalg.norm(v[:2])
        angle=float(np.rad2deg(q[self.hinge]))
        jaw=q[j.fingers[0]]-q[j.fingers[1]]
        j.steps,j.unloaded,j.saturated=steps,unloaded,saturated
        j.lost=j.sliding=j.ready=0
        j.closest_station=min(j.closest_station,station)
        j.closest_handle=min(j.closest_handle,tcp)
        j.max_angle=max(j.max_angle,angle)
        j.last=dict(phase="approach_base",hinge_deg=angle,jaw_m=float(jaw),tcp_handle_m=float(tcp),
                    station_error_m=float(station),parking_error_m=float(park),heading_error_deg=float(heading),
                    base_speed_m_s=float(speed),tilt_deg=float(tilt),both=False,finger_n=c.finger_normal.tolist(),
                    net_door_n=0.,continuous_ready_s=0.)
        self.fast_steps+=1
        return c


def exactly(x,y):
    if type(x)!=type(y): return False
    if isinstance(x,np.ndarray):
        return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
    if isinstance(x,(float,np.floating)): return struct.pack("=d",x)==struct.pack("=d",y)
    if isinstance(x,dict): return x.keys()==y.keys() and all(exactly(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)): return len(x)==len(y) and all(exactly(u,v) for u,v in zip(x,y))
    return x==y


def identical(a,b):
    # Includes signed zero, all public geometry values, counter dtypes,
    # original failure reasons, event ordering, and the rotation scratch.
    for key in (*JUDGE_DYNAMIC,"rotation"):
        if not exactly(getattr(a,key),getattr(b,key)): return key
    return None


class Monitor:
    def __init__(self,j,root,path,side,selected):
        self.j,self.root,self.path,self.side=j,root,path,side
        self.selected=selected
        self.disabled=False
        self.checked=self.old_ns=self.new_ns=0
        self.fast=None
        self.initial_version=version()
        # A restored physical prefix can populate the judge after construction.
        # The shadow copies state lazily at the first actual observation.

    def observe(self,d,q,v,contact=None,*,return_wheel_slip=True):
        j=self.j
        c=incoming(j,d,contact,return_wheel_slip)
        if self.disabled: return DoorTaskJudge.observe(j,d,q,v,contact=c)
        if self.fast is None:
            other=j if self.selected else copy(j)
            if not self.selected:
                for k in (*JUDGE_DYNAMIC,"rotation"):setattr(other,k,deepcopy(getattr(j,k)))
            self.fast=Approach(other,self.root)
        if self.selected: return self.fast.observe(d,q,v,c)
        t0=time.perf_counter_ns()
        if self.checked%2:
            self.fast.observe(d,q,v,c)
            t1=time.perf_counter_ns()
            DoorTaskJudge.observe(j,d,q,v,contact=c)
            self.old_ns+=time.perf_counter_ns()-t1;self.new_ns+=t1-t0
        else:
            DoorTaskJudge.observe(j,d,q,v,contact=c)
            t1=time.perf_counter_ns()
            self.fast.observe(d,q,v,c)
            self.new_ns+=time.perf_counter_ns()-t1;self.old_ns+=t1-t0
        self.checked+=1
        discrepancy=identical(j,self.fast.j)
        if discrepancy is not None:
            self.disabled=True
            write(self.root/"D/judge-performance"/self.initial_version/"mismatch.json",
                  dict(path=str(self.path),side=self.side,step=j.steps,field=discrepancy,time_s=float(d.time),at=now()))
        return c


def attach_training_judge(judge,root,path,side):
    root,path=Path(root),Path(path)
    folder=root/"D/judge-performance"/version()
    if (folder/"mismatch.json").is_file(): return judge
    selected=(folder/"approved.json").is_file()
    # The launcher must explicitly request shadow or approved training here.
    monitor=Monitor(judge,root,path,side,selected)
    judge._mm04_d_monitor=monitor
    judge.observe=monitor.observe
    return judge


def finish_training_judge(judge):
    monitor=getattr(judge,"_mm04_d_monitor",None)
    if monitor is None:return {}
    row=dict(source=monitor.initial_version,mode="selected" if monitor.selected else "shadow",
             side=monitor.side,path=str(monitor.path),at=now(),checked_steps=monitor.checked,steps=judge.steps,
             fast_steps=monitor.fast.fast_steps if monitor.fast else 0,matched=not monitor.disabled,
             reference_ns=monitor.old_ns,candidate_ns=monitor.new_ns,phase=judge.phase,
             failure=judge.failure["reason"] if judge.failure else None,events=len(judge.events),
             additional_physics_steps=0)
    if not monitor.selected:
        key=hashlib.sha256(str(monitor.path).encode()).hexdigest()[:20]
        write(monitor.root/"D/judge-performance"/monitor.initial_version/"checks"/(key+".json"),row)
    return row


def promote(root):
    folder=root/"D/judge-performance"/version()
    rows=[json.loads(p.read_text()) for p in sorted((folder/"checks").glob("*.json"))]
    if (folder/"mismatch.json").is_file() or not all(r["matched"] for r in rows):
        raise RuntimeError("D judge shadow mismatch; original remains active")
    if len(rows)<4 or {r["side"] for r in rows}!={"pull","push"}:
        raise ValueError("Awaiting at least four genuine completed production paths across both sides")
    steps=sum(r["checked_steps"] for r in rows)
    fast=sum(r["fast_steps"] for r in rows)
    old=sum(r["reference_ns"] for r in rows)
    new=sum(r["candidate_ns"] for r in rows)
    if steps<10000 or fast<4000 or new>=old:
        raise ValueError("Insufficient exact positive-speed production evidence")
    data=dict(at=now(),source=version(),episodes=len(rows),checked_steps=steps,fast_steps=fast,
              reference_s=old/1e9,candidate_s=new/1e9,core_speedup=old/new,
              scope="D training only; shared read-only contact sample, exact every-step state; no physical integration added")
    write(folder/"approved.json",data)
    print(json.dumps(data))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    promote(a.root)
