"""Finite original-judge local response experiments and frozen H06 ABI selection."""
import argparse
import concurrent.futures
import copy
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import read, write, signature, digest
from scripts.multimodal.mm06_policy import ROOT,LEGACY,initial,bounds,locked_backbone
from scripts.multimodal.mm05_policy import precision,load_low

B=ROOT/"B/interface"
SOURCES=sorted((LEGACY/"D/bank").glob("*/episode"))
def calculate():
    arrays={k:[] for k in ("speed","acc","track","contact")};members=[]
    for ep in SOURCES:
        m=read(ep/"metadata.json")
        if not m["success"]:continue
        members.append(str(ep))
        channels=m["action_channels"][16:22]
        offset=np.array([x["offset"] for x in channels]);scale=np.array([x["scale"] for x in channels])
        r=np.load(ep/"action_clipped.npy")[:,16:22]
        q=(np.load(ep/"proprio.npy")[:-1,16:22]-offset)/scale
        vel=np.diff(r,axis=0,prepend=r[:1])/.02
        arrays["speed"].append(abs(vel))
        arrays["acc"].append(abs(np.diff(vel,axis=0,prepend=vel[:1])/.02))
        arrays["track"].append(abs(r-q))
        arrays["contact"].append((np.load(ep/"contact.npy")>.01).any(-1))
    c=np.concatenate(arrays.pop("contact"))
    values={k:np.concatenate(v) for k,v in arrays.items()}
    # Retain separate upper tails for contact and free approach.
    stats={k:{s:np.quantile(x[mask],.997,axis=0) for s,mask in (("contact",c),("free",~c))} for k,x in values.items()}
    limits={k:np.maximum(stats[k]["contact"],stats[k]["free"]).clip(min={"acc":.1,"speed":.01,"track":.001}[k]) for k in stats}
    start=dict(offset=offset,scale=scale,base=[1.,1.],**limits)
    shrink=start|{k:v*.75 for k,v in limits.items()}
    record=dict(data=members,statistic="0.997 quantile by joint; max of original-success contact and free groups",stats=stats,candidates=[start,shrink],
                jaw="original absolute opening; unchanged scale and force limits")
    write(B/"candidates.json",record)
    return record

def start(index,point):
    from scripts.multimodal import mm05_native as native
    native.ROOT=ROOT
    snap=native.read_snapshot(point["path"])
    return native.World(dict(**snap["job"])),snap

def response(world,snap,n,low,limits,mode):
    obs=world.restore(copy.deepcopy(snap))
    a=world.writer.arrays;tick=world.ticks
    def history():
        idx=np.maximum(np.arange(world.ticks-9,world.ticks+1),0)
        h=np.stack([a["proprio"][i] for i in idx])
        p=np.stack([a["action_clipped"][i-1] if i else np.zeros(23,"f") for i in idx])
        return h,p
    total=0;conflict=0;max_relaxed=np.zeros(4);trace=[];max_door=0.;tcp=[]
    with torch.no_grad():
        for i in range(n):
            if obs["done"]:break
            h,p=history();ctx,con,rel=bounds(h[-1:],p[-1:],p[-2:-1],np.array([world.ticks==0]),np.array([.02]),limits)
            conflict+=int(con.sum());max_relaxed=np.maximum(max_relaxed,rel.reshape(4,-1).max(1))
            teacher=obs["expert"]
            request=teacher[:2] if obs["phase"]<=0 else np.zeros(2)
            arm=teacher[2:]
            if mode!="original":
                request=np.clip(request,-np.array([.07,.08])*ctx[0,9:11],np.array([.07,.08])*ctx[0,9:11])
                arm=np.clip(arm,ctx[0,2:9],ctx[0,11:18])
            hh,pp,cmd=[torch.as_tensor(np.repeat(v[None],16,axis=0),dtype=torch.float32) for v in (h,p,request)]
            legs=low(hh,pp,cmd)[0].numpy()
            obs=world.step(np.r_[legs,arm].astype("f"));total+=1
            trace.append(np.r_[world.d.qpos,world.d.qvel,world.prev])
            max_door=max(max_door,world.j.last.get("net_door_n",0.))
            tcp.append(float(world.j.last.get("tcp_handle_m",0.)))
    result=dict(controls=total,paid_substeps=world.j.steps-snap["judge"]["steps"],intersections_empty=conflict,
                max_relaxation= max_relaxed.tolist(),max_net_door_N=max_door,final_tcp_m=tcp[-1] if tcp else None,
                terminal=obs["done"],failure=world.j.failure,new_events=world.j.i-snap["judge"]["i"],settle=world.peak_continuous_settle_s)
    return result,trace

def one(i):
    path=B/f"anchors/{i:03d}.json"
    if path.is_file():return
    point=read(B/"points.json")[i]
    a=read(B/"candidates.json")["candidates"]
    precision();ident=initial(1701+i%3);low=load_low(ident["low"],"cpu").eval()
    outputs=[]
    reservation=B/f"anchors/{i:03d}.reserved"
    if reservation.exists():raise RuntimeError("Prior attempt must retain its budget: "+str(reservation))
    world,snap=start(i,point)
    write(reservation,dict(physics_substep_cap=3000,restore_substep_cap=320 if i<16 else 0))
    for name,lim in zip(("original","teacher_scale","reduced"),(a[0],*a),strict=True):
        world,snap=start(i,point)
        row,_=response(world,snap,100,low,lim,name)
        write(B/f"anchors/{i:03d}-{name}.part",row)
        outputs.append(row|dict(mode=name))
    restore=None
    if i in read(B/"restore-indices.json"):
        if world.obs["done"]:
            restore=dict(eligible=False,reason="terminated native branch",paid_substeps=0)
        else:
            boundary=copy.deepcopy(world.snapshot())
            left_world,_=start(i,point)
            left,lt=response(left_world,boundary,16,low,a[1],"reduced")
            other,_=start(i,point);right,rt=response(other,boundary,16,low,a[1],"reduced")
            exact=len(lt)==len(rt) and np.allclose(lt,rt,atol=1e-9,rtol=0.) and left["failure"]==right["failure"]
            restore=dict(eligible=True,exact=bool(exact),paid_substeps=left["paid_substeps"]+right["paid_substeps"],controls=len(lt),
                         execution_reference="previous two actual normalized references from preserved action_clipped, measured encoder state")
    write(path,dict(point=point,responses=outputs,restore=restore))
    from scripts.multimodal.mm04_de_native import close_resident_wrists
    close_resident_wrists()

def counterfactual():
    from scripts.multimodal.mm05_data import raw_obs
    from scripts.multimodal.mm05_policy import Group
    result=[]
    for seed in (1701,1702,1703):
        g=Group(initial(seed),device="cuda")
        for j,ep in enumerate(SOURCES):
            arr={k:np.load(ep/(k+".npy"),mmap_mode="r") for k in "proprio previous_action image_index image_t t rgb depth depth_valid".split()}
            for i in range(j%3+1 if j<4 else 1):
                if len([r for r in result if r["seed"]==seed])>=16:break
                t=int(np.linspace(0,len(arr["t"])-2,16,dtype=int)[(j*3+i)%16]);ix=int(arr["image_index"][t])
                h,p=[torch.as_tensor(v[np.maximum(np.arange(t-9,t+1),0)].copy(),device=g.device).repeat(16,1,1) for v in (arr["proprio"],arr["previous_action"])]
                rgb,depth,valid=[torch.as_tensor(arr[k][ix].copy(),device=g.device).unsqueeze(0).expand(16,*arr[k][ix].shape) for k in ("rgb","depth","depth_valid")]
                vis=g.enc.encode_visual(rgb,depth,valid)
                g.reset({0:read(ep/"metadata.json")["task_text"]})
                sensor=torch.tensor([arr["t"][t]-arr["image_t"][ix],1.,arr["t"][t]],dtype=torch.float32,device=g.device).repeat(16,1)
                before=g.enc.high_features(vis,g.text,h,p,sensor)[0][0]
                sensor[:,2]+=10.
                after=g.enc.high_features(vis,g.text,h,p,sensor)[0][0]
                result.append(dict(seed=seed,source=str(ep),row=t,delta=(after-before).detach().cpu().numpy().tolist()))
        # Fill remaining saved observations from distinct times of the final trajectory.
        while sum(r["seed"]==seed for r in result)<16:
            k=sum(r["seed"]==seed for r in result)
            # perturb an independently observed saved row, with the same exposure on both sides
            t=1+k; o=raw_obs(arr,t)
            h,p=[torch.tensor(v[np.maximum(np.arange(t-9,t+1),0)].copy(),device=g.device).repeat(16,1,1) for v in (arr["proprio"],arr["previous_action"])]
            ix=int(arr["image_index"][t])
            vis=g.enc.encode_visual(*[torch.as_tensor(arr[n][ix].copy(),device=g.device).unsqueeze(0).expand(16,*arr[n][ix].shape) for n in ("rgb","depth","depth_valid")])
            sensor=torch.tensor([o["time"]-o["image_t"],1.,o["time"]],device=g.device).repeat(16,1)
            before=g.enc.high_features(vis,g.text,h,p,sensor)[0][0];sensor[:,2]+=10.
            after=g.enc.high_features(vis,g.text,h,p,sensor)[0][0]
            result.append(dict(seed=seed,source=str(ep),row=t,delta=(after-before).detach().cpu().numpy().tolist()))
    write(ROOT/"A/clock.json",dict(count=len(result),extra_physics=0,counterfactual_elapsed_delta_s=10,rows=result))

def main():
    if not (B/"candidates.json").exists():calculate()
    if not (B/"points.json").exists():
        points=read(LEGACY/"D/bank/ready.json")["points"]
        front=[p for p in points if p["actual_phase"]==0]
        contacts=[p for p in points if p["actual_phase"] in (3,4) and p["path"].endswith("-00.pkl")]
        write(B/"points.json",front+contacts)
    if not (B/"restore-indices.json").exists():write(B/"restore-indices.json",list(range(16)))
    if not (ROOT/"A/clock.json").exists():
        with torch.no_grad():counterfactual()
    def worker(i):subprocess.run([sys.executable,"-m","scripts.multimodal.mm06_interface","--anchor",str(i)],check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:list(p.map(worker,range(48)))
    rows=[read(p) for p in sorted((B/"anchors").glob("*.json"))]
    score=[]
    valid_rows=[r for r in rows if len(r["responses"])==3]
    for k in (1,2):
        trials=[x["responses"][k] for x in valid_rows]
        score.append((sum(x["new_events"] for x in trials), -sum(bool(x["failure"]) for x in trials),sum(x["settle"] for x in trials),-sum(x["intersections_empty"] for x in trials)))
    selected=max(range(2),key=lambda j:score[j])
    write(B/"frozen.json",dict(limits=read(B/"candidates.json")["candidates"][selected],selected_candidate=selected,scores=score,
        anchor_count=len(rows),complete_anchors=len(valid_rows),unknown_max_substeps=sum(r.get("unknown_bound",0) for r in rows),paid_substeps=sum(r["paid_substeps"] for x in rows for r in x["responses"]),
        restore_checks=[x["restore"] for x in rows if x["restore"]],abi="physical clock and judge unchanged"))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--anchor",type=int);args=a.parse_args()
    main() if args.anchor is None else one(args.anchor)

