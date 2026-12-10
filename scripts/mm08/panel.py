"""Native-only frozen-controller evaluation. Each worker has its own world and history."""
from scripts.mm08.formal import *
from scripts.mm08.control import enable,feature,geom,task_decode,local
from scripts.mm08.physical import World,restore,clock_only,branch_snapshot,split
from scripts.multimodal.mm05_snapshot_codec import decompress
from scripts.multimodal.obs_actor import legal,language
from functools import lru_cache
from collections import deque
import pickle,mujoco as mj,faulthandler,signal
def init(cpu):
    os.sched_setaffinity(0,{cpu});torch.set_num_threads(1);faulthandler.register(signal.SIGUSR1)
@lru_cache(maxsize=5)
def load(path,h):
    assert sha(path)==h
    p=torch.load(path,map_location="cpu",weights_only=False)
    assert p["abi"]=="mm08-gru-history16-v1" and p["g2"]==sha(R/"gates/G2.json") and p["window"]==WINDOW
    m=actor();m.load_state_dict(p["model"]);return m.eval(),p
def history(w,s):
    a=s["arrays"];n=s["world"]["tick"];buf=deque(maxlen=WINDOW)
    d=mj.MjData(w.m);arm=w.teacher.arm
    for i in range(max(0,n-WINDOW+1),n):
        t=a["t"][i]
        d.qpos[:]=a["qpos"][i];mj.mj_kinematics(w.m,d)
        g,rot=geom(arm,d)
        x=legal(a["proprio"][i],a["action_clipped"][i-1] if i else np.zeros(23),a["executor"][i],language(w.job["side"],w.job["goal"]),np.array(t-a["image_t"][a["image_index"][i]]),np.array(.02))
        buf.append(np.r_[x,a["oracle"][i][:16],g,rot.T@(d.xanchor[arm.hinge]-d.site_xpos[arm.handle_id]),0.].astype("f"))
    return buf
def decode(w,o,z,family):
    y=z.copy()
    if family=="B-local":
        mp=w.writer.mapping;q=(o["p"][16:22]-mp.offset[16:22])/mp.scale[16:22]
        y[2:8]=local(q,y[2:8],mp.scale[16:22],w.cfg.get("arm_joint_rate_rad_s",1.4))
    if family=="T-IK":
        y[2:8],bad=task_decode(w,y[2:8]);w.ik_failures=getattr(w,"ik_failures",0)+int(bad)
    return y
def entrance(job):
    src=R/"cases"/job["entrance"]
    p=src/"settled.pkl.zst"
    assert sha(p)==job["snapshot_sha"] and read(src/"result.json")["events"]>=2
    s=pickle.loads(decompress(p.read_bytes()))
    assert s["judge"]["i"]==2 and len(s["judge"]["events"])==2 and not s["judge"]["failure"]
    return s
def execute(j):
    path=R/"cases"/j["name"]
    with mutex(path/"case.lock",False):
        seal(path/"spec.json",j)
        if (path/"result.json").exists():return read(path/"result.json")
        if (R/"STOP").exists():raise InterruptedError("drain requested")
        panel=j["panel"];scope=j["split"]
        if scope in ("confirmation","final","perception_confirm"):
            seal_path=A/"seals"/(j["authorization"]+".json")
            permit=read(seal_path)
            assert key(j) in permit["job_hashes"] and permit["split"]==scope and permit["panel"]==panel
        draw=split(scope)[j["i"]]
        if "entrance" in j:
            s=entrance(j)
            assert s["draw"]["id"]==draw["id"] and s["draw"]["perturbation"]==draw["perturbation"]
        else:s=None
        visual=j.get("visual",False)
        if visual and s:raise ValueError("visual evaluation requires frame zero")
        w=World(R,draw);enable(w,.003);nav=None
        try:
            if not visual:clock_only(w)
            o=restore(w,s) if s else w.observe()
            buf=history(w,s) if s else deque(maxlen=WINDOW)
            if "model" in j:
                model,pkg=load(j["model"],j["actor_sha"])
                assert pkg["family"]==j["family"] and pkg["seed"]==j["seed"]
            if visual:
                from scripts.mm07.sensors import Navigation
                assert sha(j["vision"])==j["vision_sha"] and j["family"]=="A"
                nav=Navigation(w,dict(controller="visual",vision=j["vision"]))
            if j.get("residual"):
                from scripts.mm08.downstream import load_delta
                delta=load_delta(j)
            rng=np.random.default_rng([812101,j["i"],j.get("seed",1801)])
            judge=w.j;inherited=judge.i;start=judge.steps;paid=0;partial=0;take=[];actions=[];risk=0.;near=1.e3
            role=j["role"];bound=9702
            reserve(j["name"],role,bound)
            try:
                write(path/"progress.json",identity()|dict(steps=0,decisions=0))
                while not o["done"]:
                    if paid>=bound:raise ValueError("registered native bound exceeded")
                    ph=judge.i
                    if panel=="entrance":
                        if ph==2:
                            branch_snapshot(w,path/"settled.pkl.zst");break
                        cmd=o["expert"].copy()
                    else:
                        if visual:
                            nav.estimate(o)
                            legal_x=legal(o["p"],o["prev"],o["executor"],language(draw["side"],draw["goal"]),np.array(o["time"]-o["image_t"]),np.array(.02))
                            x=np.r_[legal_x,nav.feature25,0.].astype("f")
                        else:x=feature(w,o)
                        buf.append(x)
                        while len(buf)<WINDOW:buf.appendleft(x)
                        inp=np.clip((np.stack(buf)-pkg["mean"])/pkg["std"],-10,10).astype("f")
                        with torch.inference_mode():z=model(torch.from_numpy(inp)[None])[0].numpy()*pkg["scale"]
                        base=decode(w,o,z,pkg["family"]);cmd=base.copy()
                        state=np.r_[inp[-1],base].astype("f")
                        active=bool(visual or ph in (2,3,4))
                        if active and j.get("residual"):cmd+=delta(state)
                        elif active and j.get("explore"):cmd+=rng.normal(0,.18,9)*np.array([.003,.004]+[.004]*6+[.02])
                        cmd=np.clip(cmd,-np.r_[w.actual.bounds,np.ones(7)],np.r_[w.actual.bounds,np.ones(7)])
                        if j["family"] in ("B-local","T-IK"):
                            mp=w.writer.mapping;sc=mp.scale[16:22]
                            q=(o["p"][16:22]-mp.offset[16:22])/sc
                            cap=np.minimum(.05,w.cfg.get("arm_joint_rate_rad_s",1.4)*.02/sc)
                            cmd[2:8]=np.clip(q+np.clip(cmd[2:8]-q,-cap,cap),-1,1)
                        if j.get("record"):
                            prev=actions[-1] if actions else cmd
                            smooth=float(np.square(cmd-prev).sum());departure=float(np.square(cmd-base).sum())
                            actions.append(cmd.copy())
                    partial=1
                    o=w.step(cmd,source="teacher" if panel=="entrance" else "student")
                    partial=0;paid+=1
                    net=float(judge.last["net_door_n"]);near=min(near,float(judge.last["tcp_handle_m"]))
                    risk=max(risk,net)
                    if j.get("record"):
                        terms=[2.*(judge.i-ph)+5.*judge.passed-2.*bool(judge.failure),-0.05*max(0,net-5),-.1*smooth,-.3*departure]
                        take.append(np.r_[state,cmd-base,terms,float(o["done"]),float(active)].astype("f"))
                    if paid%64==0:write(path/"progress.json",identity()|dict(steps=judge.steps-start,decisions=paid,phase=judge.i))
                if j.get("record") and take:
                    with atomic(path/"transitions.npy") as f:np.save(f,np.stack(take))
                if judge.passed or j.get("video"):
                    arr=w.writer.arrays;first=w.tick-paid
                    with atomic(path/"motion.npz") as f:np.savez_compressed(f,qpos=np.asarray(arr["qpos"])[first:],qvel=np.asarray(arr["qvel"])[first:],t=np.asarray(arr["t"])[first:],commands=np.asarray(arr["high9_applied"])[first:])
                result=dict(id=j["name"],role=role,mode="advance",panel=panel,split=scope,draw=draw["id"],task=draw["side"]+str(draw["goal"]),
                    family=j.get("family"),seed=j.get("seed"),rung=j.get("rung"),actor_sha=j.get("actor_sha"),residual_sha=j.get("residual_sha"),
                    at=now(),inherited=inherited,events=judge.i,added=judge.i-inherited,terminal=bool(o["done"]),success=bool(judge.passed),
                    new_grip=bool(inherited<=3<judge.i),full_from_start=bool(not inherited and judge.passed),paid=paid,substeps=judge.steps-start,
                    assisted=panel=="entrance",visual=visual,first_failure=judge.failure,peak_force_N=float(judge.peak_force),nearest_tcp_m=near,
                    last=judge.last,event_log=judge.events[inherited:],ik_failures=getattr(w,"ik_failures",0),physical_commands=0,
                    progress_metric="new events only",decision_peak_force=risk)
                write(path/"result.json",result)
            except BaseException:
                settle(j["name"],paid,min(judge.steps-start,paid*10),"fault",partial);raise
            settle(j["name"],paid,judge.steps-start,"complete")
            return result
        finally:
            if nav and nav.extra:nav.extra.renderer.close()
            w.close()
