"""Recover the registered originals and measure the complete legacy inference path."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.multimodal.mm03_launch import read, write

LEGACY = Path("/root/autodl-tmp/mm03-20261126")
REG = Path("results/planning/multimodal_mm04_20261201/registration.json")
CASES = (
    (59, "H9", 1702, "tr_nominal", "pull", 25),
    (104, "D23", 1701, "va_pose", "pull", 15),
    (104, "H9", 1702, "va_pose", "pull", 15),
    (104, "H9-WM", 1701, "tr_nominal", "pull", 15),
)
DIAGNOSTICS = (CASES[0], (104,"D23",1702,"tr_nominal","pull",25), (104,"H9-WM",1701,"tr_nominal","pull",25))


def directory(case):
    rnd, method, seed, scene, side, goal = case
    name = f"rounds_r{rnd}_development_{method}_{seed}_{scene}_{side}{goal}_pure"
    return LEGACY / f"B/rounds/r{rnd}/development" / name


def checkpoint(case):
    rnd, method, seed, *_ = case
    return LEGACY / f"B/rounds/r{rnd}/{method}/seed{seed}/paired/deploy.pt"


def hash_file(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else _hash(source)


def _hash(stream):
    h = hashlib.sha256()
    for data in iter(lambda:stream.read(1048576), b""):
        h.update(data)
    return h.hexdigest()


def lock(root):
    records = []
    review = read(Path("results/multimodal/mm03_20261126/review/r104/MM03-r104-summary.json"))
    latest = {(x["method"],x["seed"]): x["checkpoint"] for x in review["groups"]}
    for row in read(REG)["legacy_candidates_to_lock"]:
        for name, obj in (("best", row), ("latest", latest[row["method"],row["seed"]])):
            entry = {"method":row["method"], "seed":row["seed"], "identity":name}
            for field in ("full","deploy"):
                key = field + "_sha256"
                path = Path(obj[field])
                digest = hash_file(path)
                if digest != obj[key]:
                    raise ValueError(f"Historical {field} mismatch: {path}")
                entry.update({field:str(path),key:digest})
            records.append(entry)
    write(root / "A/legacy-lock.json", records)


def video(case, dest, title=None, *, chart_type=None, classification=None):
    from PIL import Image, ImageDraw, ImageFont
    import mujoco as mj
    from learning.b0.physics import build
    from learning.multimodal.judge import DoorTaskJudge, PHASES
    from scripts.b0.render_saved_success_hd import FPS, WIDTH, HEIGHT, verify_video
    from scripts.multimodal.collect_feasibility import teacher_config

    meta = read(case/"episode/metadata.json")
    result = read(case/"result.json")
    def array(name):
        return np.load(case/"episode"/(name+".npy"), mmap_mode="r")
    t,q,v,source = map(array, ("t","qpos","qvel","execution_source"))
    rgb, indices, stages = map(array, ("rgb","image_index","judge_phase"))
    ticks = np.rint(t / .002).astype(int)
    wanted = np.r_[np.arange(0,ticks[-1],20),ticks[-1]]
    frames = np.searchsorted(ticks,wanted)
    if (ticks[0]!=0 or result["teacher_steps"] or np.any(source) or result["mode"]!="pure"
            or list(ticks[frames])!=list(wanted) or ticks[-1]!=result["physics_steps"]):
        raise ValueError(f"Incomplete/non-student source: {case}")
    cfg = teacher_config(meta["side"],meta["target_deg"],dict(id=meta["scene_id"],perturbation=meta["perturbation"]))
    model = build(cfg)
    if meta.get("panel_rgb") is not None:
        model.geom("door_single_panel").rgba[:3] = meta["panel_rgb"]
    model.vis.global_.offwidth,model.vis.global_.offheight = WIDTH,HEIGHT
    data = mj.MjData(model)
    judge = DoorTaskJudge(model,cfg,meta["side"],meta["target_deg"])
    ctrls = array("applied_ctrl")
    substeps = array("substeps")
    from learning.b0.physics import ActionMap
    mapping = ActionMap(model)
    def recorded_state(k):
        data.qpos[:],data.qvel[:] = q[k],v[k]
        j = min(k,len(source)-1)
        data.ctrl[mapping.actuator_ids] = ctrls[j, 0 if j==k else substeps[j]-1]
        mj.mj_forward(model,data)
        return j
    chart=None
    if chart_type is not None:
        loads_by_frame=[]
        for k in frames:
            recorded_state(k)
            loads_by_frame.append(judge.meter.measure(data,wheel_slip=False).normal.copy())
        loads_by_frame=np.asarray(loads_by_frame)
        if loads_by_frame.shape!=(len(frames),4) or not np.isfinite(loads_by_frame).all():
            raise ValueError("Invalid reconstructed wheel loads")
        chart=chart_type(t[frames],loads_by_frame,judge.meter.wheel_labels)
        data=mj.MjData(model)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial.mp4")
    proc = subprocess.Popen(["ffmpeg","-loglevel","error","-y","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
         "-s",f"{WIDTH}x{HEIGHT}","-r","25","-i","pipe:0","-an","-c:v","libx264","-crf","19","-threads","2",
         "-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    font = ImageFont.truetype("DejaVuSans.ttf", 24)
    failure = result["first_failure"] or {}
    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        try:
            for frame_number,k in enumerate(frames):
                j=recorded_state(k)
                loads = loads_by_frame[frame_number] if chart else judge.meter.measure(data,wheel_slip=False).normal
                renderer.update_scene(data,camera="p6_overview")
                frame = Image.fromarray(renderer.render())
                frame.paste(Image.fromarray(rgb[indices[k]]).resize((256,256)),(WIDTH-280,120))
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0,0,WIDTH,106),fill=(22,24,28))
                stage = int(stages[j])
                pos = judge.parking if stage>=10 else judge.station
                label = (title or case.name)
                lines = [f"{label}   |   frame-zero student   |   {t[k]:.2f} s",
                         f"{PHASES[stage]}   |   {stage if k<len(source) else result['ordered_event_count']}/12   |   speed {np.linalg.norm(v[k,:2]):.3f} m/s   |   target distance {np.linalg.norm(q[k,:2]-pos):.3f} m",
                         "Wheel normals (state reconstruction, N)   "+"   ".join(f"{x:.1f}" for x in loads)]
                if chart:
                    draw.rectangle((WIDTH-281,119,WIDTH-24,376),outline=(138,151,161),width=2)
                    draw.rectangle((WIDTH-281,376,WIDTH-24,401),fill=(24,30,36))
                    draw.text((WIDTH-269,376),"Recorded wrist RGB",font=chart.text,fill=(223,230,235))
                    chart.draw(draw,frame_number)
                    lines[-1] = (f"Original first failure at {failure['step']*model.opt.timestep:.3f} s"
                                 f"   |   {failure['reason']}   |   {failure['phase']}")
                if not chart and k==frames[-1] and failure:
                    lines[-1] += "    |    "+failure["reason"]
                for idx,msg in enumerate(lines):
                    draw.text((14,2+idx*34),msg,font=font,fill="white")
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
            rc = proc.wait()
    if rc:
        raise RuntimeError(f"ffmpeg exited {rc}")
    stream = verify_video(tmp,len(frames))
    tmp.replace(dest)
    write(dest.with_suffix(".json"),dict(case=str(case),video=str(dest),source="recorded original",
          frames=len(frames),width=WIDTH,height=HEIGHT,fps=FPS,codec=stream["codec_name"],
          actual_new_integration_steps=0,physical_seconds=float(t[-1]),teacher_steps=0,
          events=result["events"],failure=failure,qpos_sha256=hash_file(case/"episode/qpos.npy"),
          wheel_normal_source="mj_forward at saved states with recorded control; reconstructed forces",
          sha256=hash_file(dest)))
    if chart:
        receipt=read(dest.with_suffix(".json"))
        receipt.update(classification=classification,teacher_substeps=0,continuous_frame0=True,
            first_failure_step=failure["step"],first_failure_seconds=failure["step"]*float(model.opt.timestep),
            media_duration_seconds=len(frames)/FPS,all_frame_pts_verified=True,
            wheel_labels=list(judge.meter.wheel_labels),wheel_plot_window_seconds=6,
            wheel_plot_max_n=chart.limit,wheel_plot_sample_hz=FPS,
            source_result_sha256=hash_file(case/"result.json"),
            recorded_qvel_sha256=hash_file(case/"episode/qvel.npy"),
            recorded_controls_sha256=hash_file(case/"episode/applied_ctrl.npy"))
        write(dest.with_suffix(".json"),receipt)


class FixedPolicy:
    """Fix width for encoders, head and low policy, keep causal cache within one episode."""
    def __init__(self, path, width=1, cache=True):
        import torch
        from learning.multimodal.mm03_task import load_task_actor
        self.torch=torch
        self.actor,self.vocab,_=load_task_actor(path,"cuda")
        self.width,self.cache=width,cache

    def reset(self,text):
        self.text=text
        self.lang=self.visual=self.exposure=None
        self.p,self.a=deque(maxlen=10),deque(maxlen=10)
        self.tick=0

    def run(self, hist, past, image, exposure, t):
        torch=self.torch
        def batch(arr):
            tensor=torch.as_tensor(np.array(arr,copy=True),device="cuda")
            return tensor.unsqueeze(0).expand(self.width,*tensor.shape).contiguous()
        with torch.inference_mode():
            if self.visual is None or self.exposure!=exposure or not self.cache:
                self.visual=self.actor.encode_visual(*(batch(x) for x in image))
                self.exposure=exposure
            if self.lang is None or not self.cache:
                self.lang=self.actor.encode_text(batch(self.vocab.encode(self.text)))
            sensor=np.array([t-exposure,1.,self.tick*.02],np.float32)
            outputs=self.actor.infer_features(self.visual,self.lang,batch(hist),batch(past),batch(sensor))
            return {k:x[0].cpu().numpy().copy() for k,x in zip(("raw","high","estimate"),outputs)}

    def step(self,p,prev,image,image_t,now,*,return_aux=False):
        if not self.p:
            self.p.extend([p]*9)
            self.a.extend([prev]*9)
        self.p.append(p); self.a.append(prev)
        result=self.run(np.stack(self.p),np.stack(self.a),image,image_t,now)
        self.tick+=1
        return result if return_aux else result["raw"]

    def close(self):
        pass


def widths(root):
    records=[]
    for case in DIAGNOSTICS:
        folder=directory(case)/"episode"
        arrays={k:np.load(folder/(k+".npy"),mmap_mode="r") for k in
              ("rgb","depth","depth_valid","t","image_t","image_index","proprio","previous_action")}
        indices=np.linspace(0,len(arrays["t"])-2,10,dtype=int)
        baseline={}
        for width in (1,8,16):
            for cache in (False,True):
                policy=FixedPolicy(checkpoint(case),width,cache)
                policy.reset(read(folder/"metadata.json")["task_text"])
                for tick in indices:
                    policy.tick=int(tick)
                    sel=np.maximum(0,np.arange(tick-9,tick+1))
                    j=arrays["image_index"][tick]
                    args=(arrays["proprio"][sel],arrays["previous_action"][sel],
                        [arrays[k][j] for k in ("rgb","depth","depth_valid")],arrays["image_t"][j],arrays["t"][tick])
                    if cache:
                        policy.run(*args)
                    out=policy.run(*args)
                    base=baseline.setdefault(tick,out["raw"])
                    records.append(dict(case=directory(case).name,tick=int(tick),width=width,cache=cache,
                                        max_abs=float(np.abs(base-out["raw"]).max())))
    write(root/"A/widths.json",dict(observations=30,results=records))


def compare_paths(root):
    groups=[]
    for i,case in enumerate(DIAGNOSTICS):
        episodes=[root/f"A/B/diagnostics/diag-{i*6+j:02d}" for j in range(6)]
        table=[]
        for a,b in ((0,1),(0,2),(3,4),(3,5),(0,3),(1,4),(2,5)):
            left,right=episodes[a],episodes[b]
            def array(d,k):
                return np.load(d/"episode"/(k+".npy"),mmap_mode="r")
            u,v=array(left,"action_raw"),array(right,"action_raw")
            n=min(len(u),len(v))
            err=np.abs(u[:n]-v[:n]).max(1)
            hits=np.flatnonzero(err)
            first=int(hits[0]) if len(hits) else None
            table.append(dict(pair=[left.name,right.name],widths=[1 if a<3 else 8,1 if b<3 else 8],
                common_decisions=n,first_nonidentical_decision=first,peak_action_difference=float(err.max()),
                first_difference=float(err[first]) if first is not None else None,
                unequal_duration=len(u)!=len(v),
                event_counts=[read(d/"result.json")["ordered_event_count"] for d in (left,right)]))
        groups.append(dict(source=directory(case).name,pairs=table))
    write(root/"A/repeatability.json",dict(fixed_selection_path="width one end-to-end eager, episode-local caches",
          repetitions_per_width=3,cases=groups))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lock","video","widths","diagnostic","compare"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--index",type=int,default=0)
    args=p.parse_args()
    root=args.root
    if args.stage=="lock":
        lock(root)
    elif args.stage=="video":
        case=directory(CASES[args.index])
        video(case,root/"A/videos"/(case.name+".mp4"))
    elif args.stage=="compare":
        compare_paths(root)
    elif args.stage=="widths":
        widths(root)
    else:
        from scripts.multimodal.mm03_b_physics import episode
        case=DIAGNOSTICS[args.index//6]
        width=(1,8)[(args.index//3)%2]
        row=read(directory(case)/"result.json")
        job={k:row[k] for k in ("mode","method","round","scene","side","goal","seed")}
        job.update(id=f"diag-{args.index:02d}",use="evaluation",partition="diagnostics",
                   checkpoint=str(checkpoint(case)))
        result=episode((str(root/"A"),job),policy_factory=lambda path,**kw:FixedPolicy(path,width))
        write(root/"A/diagnostics"/(job["id"]+".json"),dict(fixed_width=width,checkpoint=job["checkpoint"],
              initial=result["initial_state_sha256"],physics_steps=result["physics_steps"],events=result["events"],
              case=str(root/"A/B/diagnostics"/job["id"]/"result.json"),success=result["success"]))

if __name__=="__main__":
    main()

