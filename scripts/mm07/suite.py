"""Parallel native panels. Identities are locked before admission and receipts are case-granular."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import collections
import fcntl
import multiprocessing
from pathlib import Path
import numpy as np
from scripts.mm07.common import FROZEN, OLD, ROOT, REG, TASKS, digest,draw,now,read,signature,write
from scripts.mm07.native import run
from scripts.multimodal.obs_eval import ci

def once(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():write(path,value)

def base(name,i,split,role,control,offset=0):
    return dict(id=f"{name}/{i:04}",draw=draw(split,i+offset),role=role,controller=control)

def legacy(seed):return next(p for p in FROZEN["packages"] if p["seed"]==seed)
def teacher_entry(i):
    d=OLD/f"B/full/{i:04}";return read(d/"result.json")["draw"],str(d/"settled.pkl.zst")

def specs(kind,tag,opts):
    seed=opts.get("seed",1701);out=[]
    def add(j,**kw):out.append(j|kw)
    if kind=="deadzone":
        p=legacy(seed)
        for i in range(opts.get("n",32)):
            for k,zone in enumerate(REG["l0"]["deadzone_pairs_SI"]):
                j=base(tag,i,"development","diagnostics","legacy")
                add(j,id=f"{j['id']}-z{k}",policy=p["policy"],sha=p["sha256"],diagnostic=True,deadzone=zone)
    elif kind=="factorial":
        p=legacy(seed)
        entries=[teacher_entry(i) for i in range(16)]
        for i,(dr,snap) in enumerate(entries):
            for b,a in [(0,0),(1,0),(0,1),(1,1)]:
                j=base(tag,i,"train","diagnostics","factorial")
                add(j,id=f"{j['id']}-{b}{a}",draw=dr,snapshot=snap,policy=p["policy"],sha=p["sha256"],diagnostic=True,
                    teacher_base=b,teacher_arm=a,end_phase=4)
    elif kind=="data":
        for i in range(opts.get("n",64)):
            j=base(tag,i,"train","data_factory","teacher",offset=opts.get("offset",0))
            if i%12<4:
                add(j,keep=True,snapshots=list(range(1,12)) if i<4 else [2,3,4,8],teacher_attempt="full_including_DART",data_source="teacher",camera=i%24<4)
            elif i%12<8:
                add(j,controller="dart",dart=.10 if i%24<12 else .25,rep=i,keep=True,teacher_attempt="full_including_DART",data_source="dart")
            else:
                dr,snap=teacher_entry(i+opts.get("offset",0)%400 if i<112 else i%512)
                new=[(path,read(path.with_suffix(".json"))) for path in sorted((ROOT/"runs").glob(f"**/stage-{(i//4)%11+1:02}.pkl.zst")) if path.with_suffix(".json").exists()]
                new=[(p,r) for p,r in new if r["split"]=="train" and (r["origin"].split("/")[-1].split("-")[0].isdigit() and int(r["origin"].split("/")[-1].split("-")[0])%4==i%4)]
                if new:
                    path,rc=new[i%len(new)];src=read(path.parent/"spec.json");dr,snap=src["draw"],str(path)
                add(j,draw=dr,snapshot=snap,controller="dart",dart=.12 if i%24<12 else .28,rep=i+3,keep=True,
                    teacher_attempt="stage_suffix",data_source="recovery")
    elif kind=="views":
        for i in range(opts.get("n",32)):
            j=base(tag,i,"train","data_factory","teacher",offset=60000);d=j["draw"]
            d["perturbation"].update(yaw=(-1 if (i//4)%2 else 1)*(4,10,20)[(i//8)%3],dy=d["perturbation"]["dy"]+(.025 if i%2 else -.025))
            d["sensor_domain"]="off_axis_train_only"
            add(j,keep=True,camera=True,teacher_attempt="perception_recovery",sensor_source=True)
    elif kind=="truth":
        for i in range(8):
            for v in ("estimated","xy","yaw","xy+yaw"):
                j=base(tag,i,"development","diagnostics","estimated-nav-P6")
                add(j,id=f"{j['id']}-{v}",draw=j["draw"]|{"size":256},camera=True,navigation=v,end_phase=2,limit=1000,diagnostic=True)
    elif kind=="parents":
        for i in range(opts.get("n",128)):
            j=base(tag,i,opts["split"],"evaluation_and_engineering","teacher",10000)
            add(j,snapshots=[2],end_phase=3,keep=False)
    elif kind in ("panel","dagger"):
        split=opts.get("split","development");p=opts["policy"]
        for i in range(opts.get("n",32)):
            d=draw(split,i+opts.get("offset",0))
            j=base(tag,i,split,opts.get("role","evaluation_and_engineering"),opts.get("controller","oracle"))
            extra={}
            if opts.get("conditioned"):
                parent=ROOT/f"runs/parents/{split}/{i:04}"
                source=read(parent/"spec.json");d=source["draw"];extra["snapshot"]=str(parent/"stage-02.pkl.zst");extra["end_phase"]=4
            if kind=="dagger":extra.update(role=opts.get("role","oracle_rollouts"),keep=True,data_source="online_student")
            if "end_phase" in opts:extra["end_phase"]=opts["end_phase"]
            if "vision" in opts:extra.update(vision=opts["vision"],camera=True)
            add(j,draw=d,policy=p,sha=opts["sha"],camera=kind=="panel" and not opts.get("conditioned"),
                **{k:v for k,v in extra.items() if k!="camera"})
            if extra.get("camera"):out[-1]["camera"]=True
    elif kind=="contact":
        for i in range(opts.get("n",8)):
            for v in ("original","slow-reference","reference-limit"):
                j=base(tag,i,"calibration","physical_criterion_and_contact","contact")
                add(j,id=f"{j['id']}-{v}",contact_variant=v,quality=True)
    elif kind=="engineering":
        for i in range(opts.get("n",32)):
            j=base(tag,i,"development","evaluation_and_engineering","engineering-sensors")
            add(j,camera=True,vision=opts["vision"],navigation="sensors",sensor_version=opts.get("sensor_version","E0"))
    elif kind=="repeat":add(opts["original"],id=tag+"/0000",role="evaluation_and_engineering",camera=True,independent_reload=True)
    else:raise ValueError(kind)
    return out

def worker(pair):
    spec,base=pair;dest=ROOT/"runs"/spec["id"]
    if not dest.is_relative_to(ROOT/"runs"):raise ValueError(dest)
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"case.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        once(dest/"spec.json",spec)
        if signature(read(dest/"spec.json"))!=signature(spec):raise ValueError("Case identity changed")
        r=run(spec,dest)
        if spec.get("data_source"):
            from scripts.mm07.data import pack
            m,*_=pack(dest/"episode",spec["data_source"],r["loss_from"])
            write(ROOT/"data/new"/(m["key"]+".json"),m)
        if spec.get("sensor_source"):
            write(ROOT/"data/sensor"/(digest(dest/"spec.json")+".json"),dict(episode=str(dest/"episode"),spec=str(dest/"spec.json"),split="train"))
        if r.get("frame0_full") and not spec.get("independent_reload"):
            src=dict(spec=spec,case=str(dest/"result.json"),at=now(),policy=spec.get("policy"),sha=spec.get("sha"),controller=spec["controller"])
            once(ROOT/"first"/spec["controller"]/"source.json",src)
        return str(dest/"result.json")

def summary(paths):
    rows=[read(p) for p in paths]
    def metrics(a):
        n=len(a);full=sum(v.get("frame0_full",False) for v in a)
        return dict(n=n,full=int(full),formal_full=int(sum(v["success"] for v in a)),
                    reached=sum(v["ordered_event_count"]>=1 for v in a),settled=sum(v["ordered_event_count"]>=2 for v in a),
                    conditioned_grip=sum(v.get("conditioned_grip",False) for v in a),full_Wilson95=ci(n,full) if n else None,
                    minimum_tcp_m=float(np.mean([v["closest_handle_m"] for v in a])) if n else None,
                    reasons=dict(collections.Counter((v["first_failure"] or {}).get("reason","completed_or_truncated") for v in a)))
    return metrics(rows)|dict(by_task={f"{s}{g}":metrics([r for r in rows if r["side"]==s and r["goal"]==g]) for s,g in TASKS},
                unique_draws=len({signature(r["draw"]["perturbation"]) for r in rows}),cases=paths,
                actual_decisions=sum(r["paid_decisions"] for r in rows),actual_substeps=sum(r["paid_substeps"] for r in rows))

def suite(kind,tag,workers,opts):
    dest=ROOT/"suites"/tag;spec_file=dest/"spec.json";output=dest/"complete.json"
    if output.exists():return
    if spec_file.exists():ss=read(spec_file)["cases"]
    else:
        ss=specs(kind,tag,opts);once(spec_file,dict(kind=kind,tag=tag,cases=ss,opts=opts))
    pending=[(s,tag) for s in ss if not (ROOT/"runs"/s["id"]/"result.json").exists() or bool(s.get("data_source") or s.get("sensor_source"))]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for _ in pool.map(worker,pending,chunksize=1):pass
    paths=[str(ROOT/"runs"/s["id"]/"result.json") for s in ss]
    write(output,summary(paths)|dict(at=now(),kind=kind,opts=opts,source_manifest_sha=digest(spec_file)))

if __name__=="__main__":
    import json,sys
    kind,tag,workers,opts=sys.argv[1:];suite(kind,tag,int(workers),json.loads(opts))
