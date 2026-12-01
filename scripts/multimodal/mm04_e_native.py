"""Native teacher target and true-physics CF32 trajectories from actual MM04 student snapshots."""
from copy import deepcopy
import sys
import os
import pickle
import numpy as np
import mujoco as mj
from scripts.multimodal.mm03_c_native import send, receive, StudentBranch
from scripts.multimodal.mm03_adapter import CommandTeacher
from scripts.b0.eval_contact_segments import continuous_initial

def priv(b,forces,loads,action,done=False,object_state=None):
    d=b.data
    obj=b.sensors.object_state(d.qpos,d.qvel) if object_state is None else object_state
    return np.r_[d.qvel[:3],loads,forces,obj,float(done),
                 float((np.abs(action)>=.999).any())].astype(np.float32)

def recovery(path):
    with open(path,"rb") as f: anchor=pickle.load(f)
    b=StudentBranch(path)
    from scripts.multimodal.mm03_wheel_contacts import WheelNormals,wrap
    root=os.getenv("MM04_CONTACT_ROOT")
    if root and not isinstance(b.judge.meter,WheelNormals):
        b.judge.meter=wrap(b.judge.meter,root)
    cfg=b.judge.cfg
    initial,_,_=continuous_initial(b.model,cfg,None)
    teacher=CommandTeacher(b.model,initial,cfg)
    teacher.restore(anchor["teacher"])
    m=b.sensors.mapping
    targets=[]; steps=0
    for tick in range(32):
        label=teacher.before(b.data)
        raw=np.clip(teacher.original_boundary_label.raw,-1,1)
        servo=(m.offset+m.scale*raw)*m.finger_factor
        loads=np.zeros(4); forces=np.zeros(2)
        for sub in range(10):
            if sub: teacher.before(b.data)
            d=b.data
            q,v=d.qpos.copy(),d.qvel.copy()
            d.ctrl[m.actuator_ids]=servo+d.qfrc_bias[m.dof]*m.bias_gain
            mj.mj_step(b.model,d)
            c=b.judge.observe(d,q,v,return_wheel_slip=teacher.needs_wheel_slip)
            teacher.after(d,c)
            loads=np.maximum(loads,c.normal); forces=np.maximum(forces,c.finger_normal)
            steps+=1
            if b.judge.passed or b.judge.failure: break
        targets.append(priv(b,forces,loads,raw,bool(b.judge.failure)))
        if b.judge.passed or b.judge.failure: break
    return np.stack(targets),steps

class PeakContact:
    def __init__(self,source):
        self.source=source
        self.reset()
    def reset(self):
        self.forces=np.zeros(2);self.loads=np.zeros(4)
    def measure(self,*args,**kwargs):
        sample=self.source.measure(*args,**kwargs)
        self.forces=np.maximum(self.forces,sample.finger_normal)
        self.loads=np.maximum(self.loads,sample.normal)
        return sample

def serve():
    if mj.__version__!="3.3.0": raise RuntimeError("MuJoCo version mismatch")
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    sys.stdout=sys.stderr
    lanes={}
    while True:
        req=receive(src)
        if req is None: return
        op,items=req
        if op=="recovery": reply=recovery(items)
        elif op=="reset":
            lanes={k:StudentBranch(p) for k,p in enumerate(items)}
            for b in lanes.values():b.judge.meter=PeakContact(b.judge.meter)
            reply=len(lanes)
        elif op=="step":
            reply={}
            for k,action in items.items():
                b=lanes[k]
                if b.judge.passed or b.judge.failure: continue
                b.judge.meter.reset()
                r=b.advance(action)
                c=b.judge.meter
                r["extras"]=priv(b,c.forces,c.loads,action,bool(b.judge.failure),r["o"])
                reply[k]=r
        else: raise ValueError(op)
        send(dst,reply)
if __name__=="__main__": serve()
