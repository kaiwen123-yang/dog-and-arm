"""Compare original and grouped host reads on the same paid GPU states, without integrating them again."""
import time
import numpy as np
import torch
import mujoco as mj
import mujoco_warp as mw
import warp as wp

from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_gpu_env import Worlds
from scripts.multimodal.mm05_gpu_low import Pool,restore_world
from scripts.multimodal.mm05_warp_teacher import TeacherReadback


def bitwise(x,y):
    if isinstance(x,np.ndarray) or isinstance(x,(np.floating,float)):
        a,b=np.asarray(x),np.asarray(y)
        return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
    return x==y


def check(w,indices):
    indices=list(indices)
    ref=mj.MjData(w.m);candidate=mj.MjData(w.m);buf=TeacherReadback(w.m,w.d)
    old=new=0.;contacts=both=0
    for _ in range(2):
        old_obs=[]
        t=time.perf_counter()
        for k in indices:
            mw.get_data_into(ref,w.m,w.d,k)
            result=w.meter.measure(ref,wheel_slip=True)
            attrs={s:np.array(getattr(ref,s)).copy() for s in ("time","qpos","qvel","qfrc_bias","actuator_force","site_xpos","xpos","cvel","xaxis","subtree_com","xmat")}
            old_obs.append((attrs,result,ref.ncon))
        old+=time.perf_counter()-t
        t=time.perf_counter();buf.capture()
        for k,(attrs,truth,ncon) in zip(indices,old_obs,strict=True):
            buf.fill(candidate,k);got=w.meter.measure(candidate,wheel_slip=True)
            if any(not bitwise(v,np.array(getattr(candidate,s))) for s,v in attrs.items()):
                raise ValueError(("P6 observation",k))
            for field,v in vars(truth).items():
                if not bitwise(v,getattr(got,field)):
                    mw.get_data_into(ref,w.m,w.d,k)
                    diffs={}
                    for cname in ("geom","dim","efc_address","exclude","adhesion","pos","frame","friction","dist"):
                        av=np.asarray(getattr(ref.contact,cname));bv=np.asarray(getattr(candidate.contact,cname))
                        if not bitwise(av,bv):diffs[cname]=[av.reshape(-1).tolist()[:24],bv.reshape(-1).tolist()[:24]]
                    for cname in ("efc_force","nefc","ne","nf","nl","nisland"):
                        av=np.asarray(getattr(ref,cname));bv=np.asarray(getattr(candidate,cname))
                        if not bitwise(av,bv):diffs[cname]=[av.reshape(-1).tolist()[:32],bv.reshape(-1).tolist()[:32]]
                    for ci in range(ref.ncon):
                        a1=np.zeros(6);a2=np.zeros(6)
                        mj.mj_contactForce(w.m,ref,ci,a1);mj.mj_contactForce(w.m,candidate,ci,a2)
                        if not bitwise(a1,a2):diffs["first_force"]=[ci,a1.tolist(),a2.tolist()];break
                    raise ValueError(("contact field differs",w.scene,w.side,k,field,str(v),str(getattr(got,field)),diffs))
            contacts+=ncon;both+=int(truth.both)
        new+=time.perf_counter()-t
    return dict(worlds=len(indices),contact_points=contacts,bilateral=both,reference_s=old,candidate_s=new)


def main():
    wp.init();stream=wp.Stream("cuda:0");wp.set_stream(stream);torch.cuda.set_stream(wp.stream_to_torch(stream))
    trained=ROOT/"F/GPU/1701/block1/full.pt"
    cp=torch.load(trained,map_location="cpu",weights_only=False)
    p=Pool(cp["environment"]["n"],np.random.default_rng(1701));p.restore(cp["environment"])
    samples=[check(w,sorted(w.armids) or [0,1]) for w in p.worlds]
    for f in sorted((ROOT/"F/warp-pair").glob("*.npz")):
        ar=np.load(f)
        w=Worlds(range(4),str(ar["scene"]),str(ar["side"]),np.random.default_rng(1701))
        for k in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","time"):
            if k in w.t and ar[k].size:w.t[k].copy_(torch.as_tensor(ar[k],device="cuda",dtype=w.t[k].dtype).reshape_as(w.t[k]))
        mw.forward(w.g,w.d)
        samples.append(check(w,range(4)))
    ref=sum(r["reference_s"] for r in samples);new=sum(r["candidate_s"] for r in samples)
    receipt=dict(exact=True,source=digest(REPO/"scripts/multimodal/mm05_warp_teacher.py"),samples=samples,
       original_s=ref,grouped_s=new,speedup=ref/new,bilateral=sum(x["bilateral"] for x in samples),
       checkpoint_iteration=cp["iteration"],added_GPU_or_native_substeps=0)
    if not receipt["bilateral"] or ref<=new:raise ValueError(receipt)
    write(ROOT/"F/performance/mm05-warp-readback.json",receipt)
    print({k:v for k,v in receipt.items() if k!="samples"})
if __name__=="__main__":main()
