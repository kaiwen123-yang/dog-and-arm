"""One MM08 native job. No execution of legacy schedulers, scoring or release rules."""
from functools import lru_cache
import traceback,signal,faulthandler
from scripts.mm08.runtime import *
from scripts.mm08.control import *
import mujoco as mj
from scripts.mm07.native import World,clock_only,prefix_features,raw_feature
from scripts.mm07.snapshots import read_state
from scripts.multimodal.obs_actor import language
from scripts.multimodal.mm05_snapshot_codec import compress
import pickle

@lru_cache(maxsize=16)
def split(name):return read(R/"splits"/(name+".json"))
@lru_cache(maxsize=1)
def pool():return read(R/"audit/pool-index.json")["pool"]
def restore(w,s):
    o=w.restore(s,as_start=True)
    w.writer.sensors.object_state(w.d.qpos,w.d.qvel)
    w.teacher.scratch.qpos[:]=w.d.qpos;w.teacher.scratch.qvel[:]=w.d.qvel
    mj.mj_forward(w.m,w.teacher.scratch)
    if not np.array_equal(w.d.qpos,s["arrays"]["qpos"][-1]):raise ValueError("restore moved qpos")
    return o
def source(job):
    task=TASKS[job["i"]%4];i=job["i"]
    if "source" in job:
        s=read(O/"runs"/job["source"]/"spec.json")
        return s["draw"],None
    if "stage" not in job:return split(job["split"])[i],None
    stage=job["stage"];a=pool()[task][str(stage)][i//4]
    p=O/"runs"/a["source"]/f"stage-{stage:02d}.pkl.zst"
    if sha(p)!=a["sha"]:raise ValueError("snapshot digest")
    s=read_state(p)["native"]
    assert s["draw"]["split"]=="train" and s["judge"]["i"]==stage
    return s["draw"],s
def frozen(job,s,w):
    import torch
    from scripts.mm07.policy import load_actor
    torch.set_num_threads(1)
    fam,seed,u=job.get("base",["A",1702,524288])
    p=O/f"L2/{fam}/{seed}/deploy-u{u:07d}.pt"
    h=sha(p)
    assert h==read(p.parent/f"rung-{u}.json")["sha256"]
    model,_=load_actor(p)
    task=language(w.job["side"],w.job["goal"])
    hidden=torch.zeros(1,1,128)
    if s:
        x=prefix_features(s,w.job)
        with torch.inference_mode():
            for i in range(0,len(x),512):_,hidden=model.recurrent(torch.as_tensor(x[i:i+512])[None],hidden)
    @torch.inference_mode()
    def act(o,mask=False):
        nonlocal hidden
        x=raw_feature(o,task,None if w.tick==0 else float(w.writer.arrays["t"][-2]))
        if mask:x[52+16:52+22]=0.
        x=torch.from_numpy(x).view(1,1,-1)
        y,hidden=model.recurrent(x,hidden)
        return model.decode(y[:,0],x[:,0])[:,0][0].numpy().copy()
    return act,h
def branch_snapshot(w,p):
    with atomic(p) as f:f.write(compress(pickle.dumps(w.snapshot(),protocol=5)))
def run(job):
    ident=job["name"];dst=R/"cases"/ident;out=dst/"result.json"
    dst.mkdir(parents=True,exist_ok=True)
    if out.is_file():return read(out)
    seal(dst/"spec.json",job)
    begin=time.monotonic();draw,s=source(job)
    mode=job["mode"];camera=mode in ("vision","smoke","capture")
    if draw["split"] in ("confirmation","final","perception_confirm"):raise ValueError("sealed split")
    w=World(R,draw);nav=None
    try:
        if not camera:clock_only(w)
        if "lead" in job and mode!="fork":enable(w,job["lead"])
        o=restore(w,s) if s else w.observe()
        origin=w.tick;before=w.j.steps;inherited=w.j.i;paid=0
        rows=[];loads=[];start_grip=None;torch_id=None;last_action=None
        track=[];first=0;initial=None;trace=[];lastv=None
        rng=np.random.default_rng([812101,job["i"],inherited,1801])
        if mode in ("hybrid","student","fork","claw","dagger","replay","early"):
            act,torch_id=frozen(job,s,w)
        if mode=="vision":
            from scripts.mm07 import sensors
            sensors.ROOT=R
            import torch
            torch.set_num_threads(1)
            name=job["variant"]
            v=read(O/f"L3/{name}/rung-{131072 if name=='E3' else 262144}.json")
            assert sha(v["path"])==v["sha256"]
            nav=sensors.Navigation(w,dict(controller="engineering-sensors",vision=v["path"],navigation=job.get("replace")))
            torch_id=nav.sha
        if mode=="smoke":
            assert o["image"] is not None and o["image"][0].shape==(128,128,3)
        if mode=="legacy-dart":
            a=np.load(O/"runs/L1/b04/0010/dart-noise-executed.npy")
        if mode=="dart":
            noise=read(O/"data/dart.json")
            if job.get("calibration"):
                path=R/"audit/pulse-calibration.json"
                if sha(path)!=job["calibration"]:raise ValueError("changed pulse model")
                noise=read(path)
                if not noise["count"][job["i"]%4][inherited]:raise ValueError("empty disturbance cell")
        if mode=="fork":
            ep=O/"runs"/job["source"]/"episode"
            original=np.load(ep/"high9_applied.npy",mmap_mode="r")
            qlog=np.load(ep/"qpos.npy",mmap_mode="r")
            fork_i=job["fork_tick"];delta=0.
        if mode=="dagger" and job.get("student_path"):
            from scripts.mm08.learner import deploy
            act,torch_id=deploy(job,w)
        judge=w.j;observe=judge.observe
        def observed(d,q,v,**kw):
            nonlocal start_grip
            phase=judge.i
            c=observe(d,q,v,**kw)
            if phase==3 and judge.i==4:start_grip=judge.steps
            if phase==4 and start_grip is None:start_grip=judge.steps-1
            if start_grip is not None and judge.steps-start_grip<=50:
                loads.append([judge.steps,*c.finger_normal,*c.door_force,*c.supported.astype(int),judge.last["net_door_n"],judge.last["jaw_m"]])
            return c
        judge.observe=observed
        remain=sum(judge.timeouts[x] for x in __import__("learning.multimodal.judge",fromlist=["PHASES"]).PHASES[inherited:])
        bound=min(50*remain+2,job.get("limit",10000))
        reserve(ident,job["role"],bound)
        start_time=now();running=identity()|dict(name=ident,role=job["role"],start=start_time,bound=bound)
        write(dst/"progress.json",running|dict(decisions=0,steps=0))
        partial=0;valid=0;image_count=0
        try:
            while not o["done"] and paid<bound and judge.i<job.get("end",12):
                clean=o["expert"].copy();cmd=clean.copy()
                g,ref=geom(w.teacher.arm,w.teacher.scratch)
                ph=judge.i
                if mode=="fork":
                    post=w.tick>=fork_i;mask=post and job["variant"] in ("history","both")
                    pred=act(o,mask)
                    if not post:
                        delta=max(delta,float(np.max(np.abs(qlog[w.tick]-w.d.qpos))))
                        cmd=original[w.tick].copy()
                    else:
                        if initial is None:
                            if mode=="fork" and job["variant"]=="geometry":enable(w,job["lead"])
                            initial=key([w.d.qpos.tolist(),w.d.qvel.tolist(),judge.steps,w.teacher.index])
                            if job["variant"] in ("phase","both") and w.teacher.phase=="pregrasp" and aligned(g) and g[2]>.02:
                                w.teacher.index+=1;w.teacher.phase_start=w.d.time;w.teacher.good_time=0
                            first=paid
                        cmd=pred
                        if job["variant"] in ("teacher","geometry"):cmd=clean
                        if job["variant"]=="hold":cmd[2:]=w.prev[16:]
                elif mode in ("student","hybrid","early","claw","dagger"):
                    if mode!="hybrid" or ph<2:
                        cmd=act(o)
                        if mode=="claw":
                            if job["variant"]=="teacher_grip":cmd[8]=clean[8]
                            if job["variant"]=="student_grip":cmd[:8]=clean[:8]
                elif mode=="vision":cmd=nav.action(o)
                elif mode=="legacy-dart":
                    if paid<len(a):cmd=a[paid,-9:]
                elif mode=="dart" and 2<=paid<7 and ph==inherited and ph not in (1,3,5,8,11):
                    t=job["i"]%4
                    if noise["count"][t][ph]:
                        err=rng.multivariate_normal(np.zeros(9),np.asarray(noise["covariance"][t][ph]),check_valid="ignore")
                        cmd[2:8]=np.clip(clean[2:8]+.12*err[2:8],-1,1)
                elif mode=="slow" and ph in (3,4,5):
                    cmd[2:]=w.prev[16:]+.65*(cmd[2:]-w.prev[16:])
                if job.get("save_settled") and ph==2 and not (dst/"settled.pkl.zst").exists():
                    branch_snapshot(w,dst/"settled.pkl.zst")
                if job.get("collect"):
                    track.append([*feature(w,o),*clean,float(o["high9_valid"]),ph])
                if camera and o["image"] is not None:image_count+=1
                valid+=int(o["high9_valid"])
                if job.get("trace") or mode in ("fork","early","claw","legacy-dart","slow"):
                    trace.append([w.tick,ph,w.teacher.index,*g,*clean,*cmd,judge.last.get("jaw_m",0.),judge.last.get("net_door_n",0.),int(o["high9_valid"])])
                partial=1
                o=w.step(cmd,source="teacher" if mode in ("P6","v2","smoke","capture") else "student")
                partial=0;paid+=1
                if paid%64==0:write(dst/"progress.json",running|dict(at=now(),decisions=paid,steps=judge.steps-before,phase=judge.i,valid=valid))
            if mode=="smoke" and paid!=job["limit"]:raise ValueError("reset/camera regression")
            if mode=="dart" and job.get("calibration"):
                t=np.asarray(track)
                diff=np.asarray(w.writer.arrays["high9_applied"])[origin:,2:8]-t[:,113:119]
                pulse_steps=int((np.max(abs(diff),axis=1)>1e-7).sum())
                if not pulse_steps:raise ValueError("missing commanded pulse")
            if trace:
                with atomic(dst/"trace.npy") as f:np.save(f,np.asarray(trace))
            if loads:
                with atomic(dst/"grip-2ms.npy") as f:np.save(f,np.asarray(loads))
            if track:
                with atomic(dst/"labels.npy") as f:np.save(f,np.asarray(track,dtype="f"))
            if nav:
                with atomic(dst/"sensors.npz") as f:np.savez(f,nav=np.asarray(nav.rows),lidar=np.asarray(nav.ranges))
            if mode=="capture":
                arr=w.writer.arrays
                with atomic(dst/"wrist.npz") as f:
                    np.savez_compressed(f,**{k:np.asarray(arr[k]) for k in ("rgb","depth","depth_valid","image_t","image_index","proprio","executor","oracle") if k in arr})
            if job.get("video") or mode=="vision" or job.get("collect") or mode=="fork":
                arr=w.writer.arrays
                with atomic(dst/"motion.npz") as f:
                    np.savez_compressed(f,qpos=np.asarray(arr["qpos"])[origin:],qvel=np.asarray(arr["qvel"])[origin:],controls=np.asarray(arr["high9_applied"])[origin:],t=np.asarray(arr["t"])[origin:])
            row=dict(id=ident,at=now(),started=start_time,task=draw["side"]+str(draw["goal"]),split=draw["split"],draw=draw["id"],mode=mode,role=job["role"],
                 paid=paid,substeps=judge.steps-before,inherited=inherited,events=judge.i,added=judge.i-inherited,terminal=bool(o["done"]),
                 success=bool(judge.passed),full_from_start=bool(not origin and judge.passed),new_grip=bool(inherited<=3<judge.i),
                 actor_sha=torch_id,shadow=w.teacher.failure,first_failure=judge.failure,valid_targets=valid,origin_tick=origin,
                 elapsed_s=time.monotonic()-begin,first_grip_substeps=len(loads),peak_force_N=float(judge.peak_force),
                 event_log=judge.events[inherited:],last=judge.last,physical_commands=0,images=image_count,
                 first_boundary=initial,source_replay_max_abs=delta if mode=="fork" else None,
                 code_sha=sha(__file__),control_sha=sha(REPO/"scripts/mm08/control.py"))
            if mode=="dart" and job.get("calibration"):
                row.update(pulse_steps=pulse_steps,peak_delta=float(np.max(abs(diff))),calibration=job["calibration"])
            write(out,row)
        except BaseException:
            settle(ident,paid,min(10*paid,judge.steps-before),"fault",partial)
            raise
        settle(ident,paid,judge.steps-before,"complete")
        return row
    finally:
        if nav and nav.extra:nav.extra.renderer.close()
        w.close()
def main(job):
    p=R/"cases"/job["name"]
    with mutex(p/"case.lock",False):
        if (p/"result.json").is_file():return
        row=run(job)
        print(now(),row["id"],row["paid"],row["events"],(row["first_failure"] or {}).get("reason"),flush=True)
if __name__=="__main__":
    import sys
    faulthandler.register(signal.SIGUSR1)
    main(json.loads(sys.argv[1]))

