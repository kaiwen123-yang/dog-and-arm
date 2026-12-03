"""Source-identified, original-time-scale overview with the actual synchronized camera exposure."""
from collections import defaultdict
from pathlib import Path
import subprocess
import time
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.mm07.common import FROZEN,OLD,ROOT,digest,now,read,write
from scripts.multimodal.obs_native import prepare_plant,appearance
from scripts.b0.render_saved_success_hd import verify_video

def render(case,out,label):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);meta=out.with_suffix(".json")
    if meta.is_file() and out.is_file() and digest(out)==read(meta)["sha256"]:return
    case=Path(case);r=read(case);ep=case.parent/"episode";j=r["draw"]
    arr=lambda k:np.load(ep/(k+".npy"),mmap_mode="r")
    q,t,exposure,rgb=map(arr,("qpos","t","image_t","rgb"));vel=arr("qvel");ph=arr("judge_phase")
    requested,applied,oracle=map(arr,("high9_requested","high9_applied","oracle"))
    model=prepare_plant(ROOT,j["side"],j["goal"]);appearance(model,j);d=mj.MjData(model)
    model.vis.global_.offwidth=1920;model.vis.global_.offheight=1080
    opts=mj.MjvOption();opts.sitegroup[:]=0;font=ImageFont.truetype("DejaVuSans.ttf",24)
    ticks=np.rint(t/.002).astype(int);timeline=np.r_[np.arange(0,ticks[-1],20),ticks[-1]]
    source=np.searchsorted(ticks,timeline);im=np.searchsorted(exposure,t[source]+1e-8,side="right")-1
    if np.any(ticks[source]!=timeline) or ticks[0]!=0 or min(im)<0 or np.max(t[source]-exposure[im])>.100001:raise ValueError("Invalid saved timeline")
    sha=r.get("actor_sha") or r.get("sha") or r.get("navigation",{}).get("sha256") or "analytic-engineering"
    out_tmp=out.with_suffix(".partial.mp4")
    args=["ffmpeg","-loglevel","error","-nostdin","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","25","-i","pipe:0",
        "-an","-c:v","libx264","-threads","2","-crf","22","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",str(out_tmp)]
    navpath=case.parent/"sensor-stream.npz";front=None
    if navpath.is_file():
        z=np.load(navpath);front=z["front"] if "front" in z else None
    with mj.Renderer(model,1080,1920) as renderer:
        enc=subprocess.Popen(args,stdin=subprocess.PIPE)
        try:
            for idx,ei in zip(source,im):
                k=min(idx,len(ph)-1);d.qpos[:]=q[idx];mj.mj_forward(model,d)
                renderer.update_scene(d,camera="p6_overview",scene_option=opts)
                frame=Image.fromarray(renderer.render());ink=ImageDraw.Draw(frame)
                ink.rectangle((0,0,1920,91),fill=(18,22,26))
                ink.text((18,4),f"{label} | {j['side']} {j['goal']} deg | {r.get('origin')} | policy {sha[:16]} | {t[idx]:.3f} s, phase {int(ph[k])}",font=font)
                o=oracle[k]
                qq=q[idx,3:7];w,x,y,z=qq;vert=np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
                speed=float(o[14]);yaw_rate=float(vert@vel[idx,3:6])
                tcp=1000*np.linalg.norm(o[11:14]);station=1000*np.linalg.norm(o[:2])
                ink.text((18,37),f"vx/wz requested {requested[k,0]:+.4f}/{requested[k,1]:+.4f} | applied {applied[k,0]:+.4f}/{applied[k,1]:+.4f} | measured {speed:+.4f}/{yaw_rate:+.4f} m/s, rad/s | station {station:.1f} mm, TCP {tcp:.1f} mm",font=font)
                frame.paste(Image.fromarray(rgb[ei]).resize((320,320),Image.Resampling.NEAREST),(1580,98))
                ink.rectangle((1578,96,1902,420),outline="white",width=2);ink.text((1583,426),f"Wrist {exposure[ei]:.3f} s",font=font)
                if front is not None and ei<len(front):
                    frame.paste(Image.fromarray(front[ei]).resize((320,320)),(1580,475));ink.text((1583,797),"Front RGB",font=font)
                enc.stdin.write(frame.tobytes())
        finally:enc.stdin.close();code=enc.wait()
    if code:raise RuntimeError("Encoding failed")
    fmt=verify_video(out_tmp,len(source))
    from scripts.multimodal.obs_video import verify_wrist
    check=verify_wrist(out_tmp,rgb,im);out_tmp.replace(out)
    write(meta,dict(at=now(),source_case=str(case),source_case_sha256=digest(case),policy_sha=sha,draw=j["id"],role=label,origin=r["origin"],
          events=r["events"],first_failure=r["first_failure"],full=r["success"],frames=len(source),physical_duration_s=float(t[-1]),
          fps=25,dimensions=[1920,1080],first_frame=0,original_speed=True,real_wrist_exposure_check=check,sha256=digest(out),bytes=out.stat().st_size,
          physical_substeps_added=0,codec=fmt["codec_name"]))

def failures():
    groups=defaultdict(list)
    for pkg in FROZEN["packages"]:
        seed=pkg["seed"]
        pp=[(p,"frozen") for p in sorted((OLD/f"F/formal/O-ANA/{seed}/new-test").glob("*/result.json"))]
        pp +=[(p,"r4") for p in sorted((OLD/f"F/dev/O-ANA/{seed}/r4").glob("**/result.json"))]
        for path,role in pp:
            r=read(path);reason=(r["first_failure"] or {}).get("reason")
            if reason not in ("timeout:settle","timeout:reach_handle","operation_station_drift") or r["origin"]!="frame0":continue
            if role=="frozen" and r.get("actor_sha")!=pkg["sha256"]:raise ValueError("Wrong frozen failure identity")
            key=-r["peak_continuous_settle_s"] if reason=="timeout:settle" else r["closest_handle_m"]
            groups[reason].append((key,path,role,seed))
    records=[]
    for kind,entries in groups.items():
        aa=sorted(entries)
        for name,item in (("typical",aa[len(aa)//2]),("closest",aa[0])):
            key,p,src,seed=item;slug=kind.replace(":","-")+"-"+name
            file=ROOT/"videos"/(slug+".mp4");render(p,file,f"MM06-OBS {src} {seed} {slug}")
            records.append(dict(reason=kind,selection=name,scope=src,seed=seed,cases_considered=len(entries),source=str(p),file=str(file)))
    write(ROOT/"L0/video.json",dict(records=records,added_substeps=0,at=now()))

def check_contract():
    import torch
    from scripts.mm07.data import feature_arrays
    from scripts.mm07.native import prefix_features,raw_feature
    from scripts.multimodal.obs_actor import Online,language
    from scripts.multimodal.mm05_native import read_snapshot
    torch.set_num_threads(1);results=[]
    for pkg in FROZEN["packages"]:
        agent=Online(pkg["policy"],"cpu");dev=OLD/"B/full"/f"{pkg['seed']-1701:04}";snap=read_snapshot(dev/"settled.pkl.zst")
        x,y,valid,_,_,m=feature_arrays(dev/"episode");sx=prefix_features(snap,m["draw"]);n=len(sx)
        with torch.no_grad():
            X=torch.as_tensor(x[:n+1])[None];h,_=agent.model.recurrent(X);full=agent.model.actions(h[0,-1])
            _,carry=agent.model.recurrent(torch.as_tensor(sx)[None])
            oh=snap["world"]["obs"];last=snap["arrays"]["t"][-2]
            at=raw_feature(oh,language(m["side"],m["target_deg"]),last);h2,_=agent.model.recurrent(torch.from_numpy(at)[None,None],carry)
            restored=agent.model.actions(h2[0,0]);gap=float((restored-full).abs().max())
            carry1=None
            for xx in X.split(1,1): hh,carry1=agent.model.recurrent(xx,carry1)
            online_gap=float((agent.model.actions(hh[0,0])-full).abs().max())
            # Capture the error from stale hidden using one real optimizer step on these labelled training frames.
            clone=__import__("copy").deepcopy(agent.model);opt=torch.optim.Adam(clone.parameters(),lr=1.e-4)
        z,_=clone.recurrent(X[:,:64]);loss=(clone.actions(z)[0]-torch.tensor(y[:64])).square().mean()
        aid=__import__("scripts.mm07.budget",fromlist=["begin"]);tx=aid.begin(f"legacy-staleness-{pkg['seed']}","probe");assert aid.reserve(tx,1)==1
        opt.zero_grad();loss.backward();opt.step();aid.close(tx,1,0,"done","offline staleness control",False)
        with torch.no_grad():
            fresh,_=clone.recurrent(X);st,_=clone.recurrent(X[:,-1:],carry)
            stale=float((clone.actions(fresh[0,-1])-clone.actions(st[0,0])).abs().max())
        results.append(dict(seed=pkg["seed"],policy_sha=pkg["sha256"],prefix_rows=n,all_past_feature_max_abs=float(abs(sx-x[:n]).max()),
             online_observation_max_abs=float(abs(at-x[n]).max()),restored_action_max_abs=gap,online_action_max_abs=online_gap,one_update_stale_hidden_max_action_diff=stale))
    write(ROOT/"checks/causal.json",dict(rows=results,passed=all(r["all_past_feature_max_abs"]<1e-5 and r["online_observation_max_abs"]<1e-5 and r["restored_action_max_abs"]<1e-5 for r in results),physical_steps=0,paid_probe_updates=3))
if __name__=="__main__":
    import sys
    if sys.argv[1]=="contracts":check_contract()
    elif sys.argv[1]=="failures":failures()
    else:render(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
