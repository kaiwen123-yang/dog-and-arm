"""Load exact native numerical reductions for the original P6 post-step query."""
import ctypes as ct
import hashlib
import os
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

@lru_cache(maxsize=1)
def version():
    here=Path(__file__).resolve().parent
    files=(Path(__file__),here/"native/mm04_teacher_after.c",here/"correction_teacher.py",
           here/"mm03_adapter.py",here.parent/"p6_base.py",here.parent/"p6_arm.py")
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()

@lru_cache(maxsize=1)
def enabled():
    root=os.getenv("MM04_CONTACT_ROOT")
    if not root:return False
    if os.getenv("MM04_VERIFY_TEACHER_KERNEL")=="1":return True
    try:
        receipt=json.loads((Path(root)/"resources/teacher-kernels/approved.json").read_text())
        return receipt.get("version")==version() and receipt.get("passed") is True
    except (OSError,ValueError):return False

@lru_cache(maxsize=1)
def _kernel():
    root=os.getenv("MM04_CONTACT_ROOT")
    if not enabled():return None
    import fcntl
    import mujoco as mj
    if mj.__version__!="3.3.0":return None
    source=Path(__file__).with_name("native")/"mm04_teacher_after.c"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    directory=Path(root)/"resources"/"teacher-kernels"
    directory.mkdir(parents=True,exist_ok=True)
    dst=directory/f"poststep-{digest}.so"
    with (directory/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dst.exists():
            tmp=directory/f".{dst.name}.{os.getpid()}"
            include=Path(mj.__file__).resolve().parent/"include"
            subprocess.run(["cc","-O3","-fPIC","-shared","-fno-fast-math","-ffp-contract=off",f"-I{include}",str(source),"-o",str(tmp)],check=True)
            os.replace(tmp,dst)
    library=ct.CDLL(str(dst))
    if library.mm04_teacher_abi()!=mj.mj_version():raise ValueError("P6 teacher native ABI mismatch")
    fn=library.mm04_teacher_after
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,
                 ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn

class PostStep:
    @classmethod
    def for_teacher(cls,teacher):
        try:fn=_kernel()
        except (OSError,subprocess.SubprocessError):return None
        return cls(teacher,fn) if fn is not None else None

    def __init__(self,teacher,fn):
        self.fn=fn
        self.model=teacher.model._address
        self.arm=np.ascontiguousarray(teacher.arm.ik.q,dtype=np.int32)
        self.bounds=np.ascontiguousarray(teacher.arm_bounds,dtype=np.float64)
        self.limits=teacher.force_limit
        if (self.limits.shape!=(teacher.model.nu,) or self.limits.dtype!=np.float64 or self.limits.strides[0]%8 or
                self.bounds.shape!=(len(self.arm),2) or min(self.arm)<0 or max(self.arm)>=teacher.model.nq):
            raise ValueError("unexpected P6 native model layout")
        self.fixed=(self.arm.ctypes.data,len(self.arm),self.bounds.ctypes.data,self.limits.ctypes.data,self.limits.strides[0]//8)

    def evaluate(self,data,old,fraction,duration,dt):
        if old.shape!=self.limits.shape or old.dtype!=np.float64 or not old.flags.c_contiguous:
            raise ValueError("invalid native P6 saturation state")
        new=np.empty_like(old)
        faults=self.fn(self.model,data._address,*self.fixed,fraction,duration,dt,old.ctypes.data,new.ctypes.data)
        return new,faults
