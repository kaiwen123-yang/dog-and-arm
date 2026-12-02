"""B-only native wheel/leg interval. Mixed contacts fall back on the very same solved step."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

I=ct.c_int
D=ct.c_double
P=ct.c_void_p
class Config(ct.Structure):
    _fields_=[("actuator",I*23),("dof",I*23),("arm",I*6),("floor",I),("root_q",I),
              ("bias",D*23),("effort",D*23),("low",D*6),("high",D*6),
              ("min_load",D),("max_unloaded",D),("max_sat",D),("max_tilt",D)]


@lru_cache(maxsize=1)
def compiled(root):
    import fcntl
    src=Path(__file__).parent/"native"
    files=[src/"mm04_b_local.c",src/"mm03_wheel_normals.c"]
    key=hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]
    folder=Path(root)/"B/collector-cache/resources/native_contacts"
    folder.mkdir(parents=True,exist_ok=True)
    so=folder/f"local_{key}.so"
    home=Path(mj.__file__).parent
    with (folder/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(f".{os.getpid()}.part")
            subprocess.run(["cc","-std=c11","-O2","-fPIC","-shared","-fno-fast-math","-ffp-contract=off",
                "-Wall","-Wextra","-Werror",f"-I{home/'include'}",*map(str,files),str(home/"libmujoco.so.3.3.0"),
                "-lm",f"-Wl,-rpath,{home}","-o",str(tmp)],check=True)
            tmp.replace(so)
    library=ct.CDLL(str(so))
    if library.mm03_native_abi()!=mj.mj_version(): raise RuntimeError("Local step ABI mismatch")
    fn=library.mm04_b_advance
    fn.argtypes=[P,P,ct.POINTER(Config),ct.POINTER(I),P,I,P,ct.POINTER(I)]
    fn.restype=I
    obs=library.mm04_b_observe
    obs.argtypes=[P,P,ct.POINTER(Config),ct.POINTER(I),P,ct.POINTER(I)]
    obs.restype=I
    traced=library.mm05_b_advance
    traced.argtypes=fn.argtypes+[P]
    traced.restype=I
    return fn,obs,traced


class LocalStep:
    reasons=(None,"wheel_support","tilt","saturation","arm_joint_limit","nonfinite_or_solver_warning")
    supports=tuple(np.array([bool(i & (1<<w)) for w in range(4)]) for i in range(16))
    def __init__(self,root,model,d,m,judge,drive,cfg,age):
        if model.nu!=23 or age.dtype!=np.int64 or len(age)!=23: raise ValueError("Unexpected native actuator ABI")
        self.fn,self.observe,self.traced=compiled(root)
        self.model,self.data=model._address,d._address
        self.age=age
        self.map=judge.meter.indices
        self.config=Config((I*23)(*m.actuator_ids),(I*23)(*m.dof),(I*6)(*judge.arm_q),judge.meter.floor,
            drive.root_q,(D*23)(*m.bias_gain),(D*23)(*judge.effort),(D*6)(*judge.ranges[:,0]),(D*6)(*judge.ranges[:,1]),
            judge.meter.wheel_threshold_n,cfg["unloaded_limit_s"],cfg["sat_limit_s"],np.deg2rad(cfg["tilt_limit_deg"]))
        self.status=(I*4)()

    def advance(self,n,servo,unloaded,samples=None):
        self.status[0]=unloaded
        if servo.dtype!=np.float64 or not servo.flags.c_contiguous: raise ValueError("Unexpected native servo layout")
        args=(self.model,self.data,ct.byref(self.config),self.map,servo.ctypes.data,n,self.age.ctypes.data,self.status)
        count=self.fn(*args) if samples is None else self.traced(*args,samples.ctypes.data)
        unloaded,pending,mask,reason=self.status
        return count,unloaded,bool(pending),self.supports[mask],self.reasons[reason]
