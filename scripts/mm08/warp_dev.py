"""Repeat MM07 windows with separate new counters, output root and XML control."""
import os, sys, subprocess
from scripts.mm08.runtime import *
from scripts.mm07 import warp as source
from scripts.mm08.io8 import *
import numpy as np
import mujoco as mj

D=R/"L6"
class PairBudget:
    @staticmethod
    def begin(name,role):
        return ("backend-"+sys.argv[-1]+"-"+name.replace("/","-"),"warp" if role=="warp_gpu" else "L6")
    @staticmethod
    def reserve(tx,n):
        reserve(*tx,n)
        return n
    @staticmethod
    def close(tx,n,s,status,detail,*rest):
        settle(tx[0],n,s,status)
        append(D/"progress.jsonl",dict(at=now(),name=tx[0],n=n,steps=s,status=status))
def benchmark():
    import warp as wp,mujoco_warp as mw,torch
    wp.config.kernel_cache_dir=str(D/"warp-cache");wp.init()
    stream=wp.Stream("cuda:0");wp.set_stream(stream);torch.cuda.set_stream(wp.stream_to_torch(stream))
    a=np.load(D/"input-0-2.npz")
    m=mj.MjModel.from_xml_string(source.xml("pull"));gm=mw.put_model(m)
    for n in (1,32,128,512,1024):
        p=D/f"speed-{n}.json"
        if p.exists():continue
        if gpu()["free_MiB"]<18000:break
        gd=mw.make_data(m,nworld=n,nconmax=192,njmax=640)
        def reset():
            for k in (*source.STATE,"time"):
                v=np.array(a[k])
                if v.size:
                    dst=wp.to_torch(getattr(gd,k))
                    dst.copy_(torch.as_tensor(v,device="cuda",dtype=dst.dtype).reshape(1,-1).expand(n,-1).reshape_as(dst))
            mw.forward(gm,gd)
            for k,b in (("qacc_warmstart","qacc_warmstart"),("qfrc_bias","bias")):
                dst=wp.to_torch(getattr(gd,k));dst.copy_(torch.as_tensor(a[b],device="cuda",dtype=dst.dtype).expand_as(dst))
        reset()
        with wp.ScopedStream(stream):
            with wp.ScopedCapture() as graph:mw.step(gm,gd)
        iv=torch.as_tensor(a["actuator_ids"],device="cuda",dtype=torch.long)
        ctrl=wp.to_torch(gd.ctrl)
        name=f"benchmark-{n}";reserve(name,"warp",n*50)
        wp.synchronize();t=time.monotonic();reset()
        commands=torch.as_tensor(a["control"].reshape(-1,23),device="cuda",dtype=ctrl.dtype)
        wp.synchronize();t0=time.monotonic()
        for u in commands:
            ctrl[:,iv]=u
            wp.capture_launch(graph.graph,stream=stream)
        wp.synchronize();t1=time.monotonic()
        pos=wp.to_torch(gd.qpos).cpu().numpy();flags=wp.to_torch(gd.overflow).cpu().numpy()
        t2=time.monotonic();steps=n*len(commands)
        settle(name,steps//10,steps,"benchmark")
        write(p,dict(worlds=n,substeps=steps,physics_sps=steps/(t1-t0),including_reset_sps=steps/(t2-t),
              finite=bool(np.isfinite(pos).all()),overflow_worlds=int(np.count_nonzero(flags)),gpu=gpu(),scope="one pull15 window, open loop only"))
        print(read(p),flush=True);del gd,ctrl
def main(mode):
    source.D=D;source.ROOT=R;source.budget=PairBudget
    D.mkdir(exist_ok=True)
    if mode=="prepare":
        windows=[]
        for p in read(O/"L6/inputs.json")["windows"]:
            path=D/Path(p).name
            if not path.exists():path.symlink_to(p)
            assert sha(p)==sha(path)
            windows.append(str(path))
        assert len(windows)==32
        seal(D/"inputs.json",dict(windows=windows,hashes=list(map(sha,windows)),n=len(windows)))
        for part in ("native","xml33","matched","gpu","compare","speed"):
            exe=sys.executable if part in ("native","xml33","compare") else source.WENV
            subprocess.run([exe,"-u","-m","scripts.mm08.warp_dev",part],check=True)
    elif mode=="xml33":
        # Use exactly the same XML as the matched CPU and Warp paths, with native 3.3.
        for p in read(D/"inputs.json")["windows"]:
            dest=D/(Path(p).stem+"-xml33.npz")
            if dest.exists():continue
            ar=np.load(p);side=str(ar["side"]);m=mj.MjModel.from_xml_string(source.xml(side))
            d=mj.MjData(m);d.time=float(ar["time"])
            for k in source.STATE:
                if getattr(d,k).size:getattr(d,k)[:]=ar[k]
            mj.mj_forward(m,d);d.qacc_warmstart[:]=ar["qacc_warmstart"];d.qfrc_bias[:]=ar["bias"]
            meter=source.ContactMeter(m,"preview_floor","front" if side=="pull" else "back")
            name=dest.stem;reserve(name,"L6",len(ar["control"]))
            rows=[];site=m.site("p4_grasp").id
            for vals in ar["control"].reshape(-1,23):
                d.ctrl[ar["actuator_ids"]]=vals;mj.mj_step(m,d);c=meter.measure(d,wheel_slip=False)
                rows.append([*d.qpos[:7],*d.site_xpos[site],np.linalg.norm(c.door_force),bool(c.unexpected)])
            with atomic(dest) as f:np.savez(f,rows=np.array(rows),overflow=bool(d.warning.number.any()))
            settle(name,len(rows)//10,len(rows),"done")
    elif mode in ("native","matched"):source.traj_cpu(mode)
    elif mode=="gpu":source.gpu()
    elif mode=="compare":
        source.compare()
        rows=[]
        for p in read(D/"inputs.json")["windows"]:
            def load(s):return np.load(D/(Path(p).stem+"-"+s+".npz"))["rows"]
            for a,b in [("native","xml33"),("xml33","matched"),("matched","gpu")]:
                x,y=load(a),load(b)
                rows.append(dict(window=Path(p).stem,pair=[a,b],tcp_p95_mm=float(1000*np.quantile(np.linalg.norm(x[:,7:10]-y[:,7:10],axis=1),.95)),force_delta=abs(x[:,10].max()-y[:,10].max())))
        write(D/"attribution.json",rows)
    elif mode=="speed":benchmark()
if __name__=="__main__":main(sys.argv[1])

