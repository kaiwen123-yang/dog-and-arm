"""Render the actual solved trajectory with its synchronized, held physical wrist exposures."""
import argparse
from pathlib import Path
import subprocess
import time
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.b0.render_saved_success_hd import verify_video
from scripts.multimodal.obs_budget import read,put,digest,guard,result_root
from scripts.multimodal.obs_native import prepare_plant,appearance,scenes,teacher_config,build,PUBLIC

def verify_wrist(path,images,vis):
    args=["ffmpeg","-v","error","-nostdin","-threads","2","-i",str(path),"-vf","crop=320:320:1580:98",
          "-f","rawvideo","-pix_fmt","rgb24","-threads","2","pipe:1"]
    proc=subprocess.Popen(args,stdout=subprocess.PIPE)
    errors=[];last=None;ref=None;size=320*320*3
    try:
        for idx in vis:
            raw=proc.stdout.read(size)
            if len(raw)!=size:raise ValueError("Truncated decoded wrist inset")
            if idx!=last:
                ref=np.asarray(Image.fromarray(images[idx]).resize((320,320),Image.Resampling.NEAREST),dtype=np.int16)
                last=idx
            errors.append(float(np.abs(np.frombuffer(raw,np.uint8).reshape(320,320,3)-ref).mean()))
        if proc.stdout.read(1):raise ValueError("Extra video frame beyond recorded time sequence")
    finally:
        proc.stdout.close();code=proc.wait()
    if code or max(errors)>12.:raise ValueError("Decoded wrist is inconsistent with its indexed original RGB exposure")
    return dict(frames_checked=len(errors),unique_recorded_exposures=len(set(vis.tolist())),
                mean_rgb8_abs_error=float(np.mean(errors)),worst_frame_mean_rgb8_abs_error=max(errors),
                source="Decoded H.264 inset compared against same or last preceding uncompressed exposure in source trajectory")


def render(root,case,out,role):
    root=result_root(root);case=Path(case);out=Path(out);ep=case.parent/"episode"
    out.parent.mkdir(exist_ok=True,parents=True)
    with guard(out.with_suffix(".lock")):
        manifest=out.with_suffix(".json")
        if manifest.exists() and out.exists():
            rec=read(manifest)
            if rec["source_case_sha256"]!=digest(case) or rec["sha256"]!=digest(out):raise ValueError("Published video identity changed")
            row=read(case)
            if row.get("policy") and rec.get("source_checkpoint")!=row["policy"]:
                rec.update(source_checkpoint=row["policy"],source_policy_sha256=row.get("actor_sha"))
                put(manifest,rec)
            if "decoded_wrist_check" not in rec:
                t=np.load(ep/"t.npy");itime=np.load(ep/"image_t.npy");ticks=np.rint(t/.002).astype(int)
                wanted=np.r_[np.arange(0,ticks[-1],20),ticks[-1]]
                vis=np.searchsorted(itime,t[np.searchsorted(ticks,wanted)]+1e-8,side="right")-1
                rec["decoded_wrist_check"]=verify_wrist(out,np.load(ep/"rgb.npy",mmap_mode="r"),vis)
                put(manifest,rec)
            return rec
        r=read(case);j=r["draw"]
        q=np.load(ep/"qpos.npy",mmap_mode="r");t=np.load(ep/"t.npy");images=np.load(ep/"rgb.npy",mmap_mode="r")
        exp=np.load(ep/"image_t.npy");ex=np.load(ep/"execution_source.npy");ticks=np.rint(t/.002).astype(int)
        if r["origin"]!="frame0" or ticks[0]!=0 or ticks[-1]!=r["physics_steps"] or len(q)!=len(ticks):
            raise ValueError("A complete recorded frame-zero episode is required")
        if j["method"]=="V-ANA" and (np.any(ex) or r["teacher_steps"]):raise ValueError("V-ANA video has intervention")
        if role=="first-visual-success" and (not r["success"] or r["ordered_event_count"]!=12 or j["method"]!="V-ANA"):
            raise ValueError("First video requires full V-ANA frame0 success")
        if j.get("legacy"):
            sc=scenes()[j["scene"]] if j["scene"] in PUBLIC else read(root/"F/heldout-open.json")["scenes"][j["scene"]]
            m=build(teacher_config(j["side"],j["goal"],sc))
            if sc.get("panel_rgb"):m.geom("door_single_panel").rgba[:3]=sc["panel_rgb"]
        else:
            m=prepare_plant(root,j["side"],j["goal"]);appearance(m,j)
        m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080
        d=mj.MjData(m);option=mj.MjvOption();option.sitegroup[:]=0
        want=np.r_[np.arange(0,ticks[-1],20),ticks[-1]]
        idx=np.searchsorted(ticks,want)
        if not np.array_equal(ticks[idx],want):raise ValueError("A solver boundary is missing for a real-time frame")
        vis=np.searchsorted(exp,t[idx]+1e-8,side="right")-1
        if min(vis)<0 or max(vis)>=len(images) or max(t[idx]-exp[vis])>.1000001:raise ValueError("Noncausal or stale wrist stream")
        font=ImageFont.truetype("DejaVuSans.ttf",25)
        tmp=out.with_suffix(".partial.mp4")
        ff=["ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","25",
            "-i","pipe:0","-an","-c:v","libx264","-crf","19","-preset","veryfast","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
        terminal=r["first_failure"] or {}
        outcome="12/12 complete" if r["success"] else str(terminal.get("reason","budget boundary"))
        with mj.Renderer(m,1080,1920) as renderer:
            proc=subprocess.Popen(ff,stdin=subprocess.PIPE);last_id=None;inset=None
            try:
                for k,im in zip(idx,vis):
                    d.qpos[:]=q[k];mj.mj_forward(m,d);renderer.update_scene(d,camera="p6_overview",scene_option=option)
                    frame=Image.fromarray(renderer.render());p=ImageDraw.Draw(frame)
                    p.rectangle((0,0,1920,73),fill=(18,21,24))
                    p.text((18,4),f"{role}  |  {j['method']}  |  {j['side']} {j['goal']} deg  |  {j['id']}",font=font)
                    p.text((18,39),f"Native simulation {t[k]:.3f} s  |  {outcome}",font=font)
                    if im!=last_id:
                        inset=Image.fromarray(images[im]).resize((320,320),Image.Resampling.NEAREST);last_id=im
                    frame.paste(inset,(1580,98));p.rectangle((1578,96,1902,420),outline="white",width=2)
                    p.rectangle((1578,420,1902,458),fill=(18,21,24));p.text((1583,425),f"Wrist  {exp[im]:.3f} s",font=font)
                    proc.stdin.write(frame.tobytes())
            finally:proc.stdin.close();code=proc.wait()
            if code:raise RuntimeError("ffmpeg failed")
        probe=verify_video(tmp,len(idx));tmp.replace(out)
        rec=dict(file=str(out),role=role,method=j["method"],source_case=str(case),source_case_sha256=digest(case),
                 source_episode=str(ep),source_checkpoint=r.get("policy") or r.get("checkpoint") or j.get("checkpoint"),source_policy_sha256=r.get("actor_sha"),
                 native_resolution=list(images.shape[1:3]),synchronized_wrist="latest recorded physical RGB exposure at or before source frame",
                 output_resolution=[1920,1080],fps=25,frames=len(idx),physical_duration_s=float(t[-1]),full_decode_and_pts_verified=True,
                 original_speed=True,first_frame0_step=0,last_native_step=int(ticks[-1]),new_physics_substeps=0,sha256=digest(out),
                 teacher_decisions=r["teacher_steps"],events=r["ordered_event_count"],success=r["success"],failure=r["first_failure"],
                 draw=j,codec=probe["codec_name"],decoded_wrist_check=verify_wrist(out,images,vis))
        put(manifest,rec);return rec

def representative(root,role):
    if role=="teacher":
        stage=read(root/"B/gate.json");paths=[Path(x["path"]) for x in stage["cases"]]
    else:
        score=read(root/"F/dev/O-ANA/1701/r0/score.json")
        if not score:raise ValueError("First fixed 32-case Oracle suite is pending")
        paths=[Path(f) for f in score["cases"]]
    if not paths:raise ValueError("No registered cases for representative")
    population=[(p,read(p)) for p in paths]
    best=max(r["ordered_event_count"] for _,r in population)
    subset=sorted((r["physics_steps"],str(p),p) for p,r in population if r["ordered_event_count"]==best)
    p=subset[(len(subset)-1)//2][2]
    return render(root,p,root/f"F/videos/{role}-matched-overview-wrist.mp4",role+" feasibility" if role=="teacher" else "Oracle development")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--role",default="teacher");p.add_argument("--case",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args();r=render(a.root,a.case,a.out,a.role) if a.case else representative(result_root(a.root),a.role)
    print(r["file"],r["sha256"])
