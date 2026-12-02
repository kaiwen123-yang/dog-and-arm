"""Publish small native evidence on ordinary main pushes. Large restore packages stay on D54."""
from collections import Counter,defaultdict
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import evaluate,conditions,score,rank
from scripts.multimodal.mm05_task import reservation
PUB=REPO/"results/multimodal/mm05_20261202"
REPORT=REPO/"reports/MULTIMODAL_MM05_RESULTS.md"


def now():return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(["bash","scripts/multimodal/mm04_git.sh",*map(str,args)],cwd=REPO,text=True).strip()


def push(message,paths,receipt):
    PUB.mkdir(parents=True,exist_ok=True)
    with (ROOT/"F/publication.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        git("add","--sparse","--",*[str(Path(x).relative_to(REPO)) for x in paths])
        if git("diff","--cached","--name-only"):
            git("commit","-m",message)
        while True:
            try:
                git("fetch","origin","main")
                git("merge","--no-edit","origin/main")
                sha=git("rev-parse","HEAD")
                git("push","origin","HEAD:main")
                git("fetch","origin","main")
                remote=git("rev-parse","FETCH_HEAD")
                subprocess.run(["git","merge-base","--is-ancestor",sha,remote],check=True,cwd=REPO)
                if git("rev-parse",f"{sha}:results/multimodal/mm05_20261202/manifest.json")!=git("rev-parse",f"{remote}:results/multimodal/mm05_20261202/manifest.json"):
                    raise RuntimeError("Remote manifest changed during readback")
                names=sorted({str(x.relative_to(REPO)) for x in paths})
                sent=git("ls-tree","-r",sha,"--",*names)
                fetched=git("ls-tree","-r",remote,"--",*names)
                if sent!=fetched or len(fetched.splitlines())!=len(names):raise RuntimeError("Remote payload readback mismatch")
                verified=now()
                result=dict(commit=sha,remote_main=remote,verified=verified,files=names,
                            verified_payload_git_objects=fetched.splitlines(),
                            manifest_blob=git("rev-parse",f"{remote}:results/multimodal/mm05_20261202/manifest.json"))
                if Path(receipt)==ROOT/"F/published-final.json":
                    from scripts.multimodal.mm05_pace import DELIVERY
                    result.update(requested_delivery=DELIVERY.isoformat(),met_requested_delivery=datetime.fromisoformat(verified)<=DELIVERY)
                write(receipt,result)
                return sha
            except subprocess.CalledProcessError as e:
                if git("diff","--name-only","--diff-filter=U"):raise RuntimeError("Concurrent conflicting main edits") from e
                # Remote transport failures may be transient. The already committed payload is immutable.
                print(f"Git transport retry: {e.returncode}",flush=True);time.sleep(30)


def meter():
    parts=[]
    for p in sorted((ROOT/"B").glob("L05-*/*/block*/progress.json")):
        j=read(p);parts.append(dict(path=str(p),group="B",method=j["method"],seed=j["seed"],block=p.parent.name,paid=j["paid"]))
    for p in sorted((ROOT/"D").glob("*/*/*/block*/progress.json")):
        j=read(p);parts.append(dict(path=str(p),group="D",stage=p.parts[-5],method=p.parts[-4],seed=p.parts[-3],block=p.parts[-2],
             paid=j["paid"],updates={k:n-j.get("start_counts",{}).get(k,0) for k,n in j["updates"].items()}))
    for p in sorted((ROOT/"F/GPU").glob("*/block*/progress.json")):
        parts.append(dict(path=str(p),group="GPU",method="L05-PPO-GPU",seed=p.parts[-3],block=p.parts[-2],paid=read(p)["paid"]))
    for p in sorted((ROOT/"E").glob("*/fit.json")):
        j=read(p);parts.append(dict(group="E",path=str(p),seed=p.parts[-2],updates={k:j[k] for k in ("WM_updates","bridge_updates")}))
    for p in sorted((ROOT/"C").glob("*/*/progress.json")):
        parts.append(dict(group="C",path=str(p),seed=p.parts[-3],variant=p.parts[-2],updates=read(p)["updates"]))
    stats=read(ROOT/"F/status.json");gpu=[]
    log=ROOT/"F/resources.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                j=json.loads(line)
                if "busy_pct" in j:gpu.append(j)
            except ValueError:continue
    perf=dict(samples=len(gpu))
    if gpu:perf.update(interval_s=15,gpu_busy_p50=float(np.median([x["busy_pct"] for x in gpu])),
              gpu_busy_p95=float(np.percentile([x["busy_pct"] for x in gpu],95)),max_vram_MiB=max(x["used_MiB"] for x in gpu))
    measured=ROOT/"F/throughput.jsonl"
    if measured.exists():
        windows=[json.loads(x) for x in measured.read_text().splitlines() if x.strip()]
        if len(windows)>1:
            a,b=windows[0],windows[-1];seconds=b["sample_epoch"]-a["sample_epoch"]
            perf.update(measured_window_s=seconds,valid_students_per_s=(b["students"]-a["students"])/seconds,
                actual_student_substeps_per_s=(b["student_substeps"]-a["student_substeps"])/seconds,
                CPU_busy_cores=(b["cpu_s"]-a["cpu_s"])/seconds,window_gpu_median=float(np.median([w["gpu_busy_pct"] for w in windows])))
    return dict(as_of=now(),status=stats,chains=parts,resource_windows=perf)


def milestones():
    out={}
    for name,f in {"online_Q9":"A/online-Q9-loss.json","terminal":"A/terminal-check.json","A0":"A/A0-initial-parent.json","A1":"A/A1-main-low.json","restore":"D/bank/verification.json",
        "bank":"D/bank/ready.json","E_first_contact":"E/touch-complete.json","early_sample_retention":"F/early-retention.json","backend":"F/backend-comparison.json","GPU_shape":"F/GPU/shape.json","GPU":"F/GPU-result.json",
        "C":"C/admission.json","E":"E/admission.json","CUR_block2":"D/CUR-block2.json","formal":"F/formal.json"}.items():
        p=ROOT/f
        if p.exists():out[name]=dict(path=str(p),sha256=digest(p))
    return out


def update_text(path,section):
    text=path.read_text();start="<!-- mm05-execution-live -->";end="<!-- /mm05-execution-live -->"
    text=section.strip()+"\n"
    payload=f"{start}\n{text}{end}\n"
    prior=path.read_text()
    if start in prior:prior=prior[:prior.index(start)]+payload+prior[prior.index(end)+len(end):].lstrip("\n")
    else:
        title,sep,rest=prior.partition("\n")
        prior=title+"\n\n"+payload+"\n"+rest
    path.write_text(prior)


def state_files(final=False):
    PUB.mkdir(parents=True,exist_ok=True)
    current=meter();write(PUB/"status.json",current)
    manifest=read(PUB/"manifest.json")
    manifest.update(state="complete" if final else "running",last_verified=now(),source_registration_commit="0e850da1ee2222c900678b6dab92b6df02019b35",
        code_base_at_snapshot=git("rev-parse","HEAD"),physics_version="3.3.0",student_decision_quota_max=44826624,
        isolated_warp_setup="bash scripts/multimodal/mm05_warp_setup.sh",GPU_versions={"mujoco":"3.17.0","mujoco-warp":"3.17.0","warp-lang":"1.20.0"},
        resource_config=dict(vcpu=25,gpu_MiB=97887,native_reference_workers=18,behavior_batch=16),progress=str(ROOT/"F/status.json"),
        milestone_receipts=milestones(),heldout_open=(ROOT/"F/heldout-open.json").exists(),hardware_motion_commands=0,
        large_assets=dict(root=str(ROOT),native_trajectories="D/<stage>/<method>/<seed>/block*/episodes",
               learner_checkpoints="D/<stage>/<method>/<seed>/block*/full.pt",GPU_low="F/GPU/<seed>/block*/full.pt",
               curriculum="D/bank/ready.json",resource_history="F/resources.jsonl",registration=REG.relative_to(REPO)),
        execution_committed_by="git history of this manifest",session="dog-arm-mm05-20261202")
    write(PUB/"manifest.json",manifest)
    paths=[PUB/"status.json",PUB/"manifest.json"]
    limitations=ROOT/"F/early-retention.json"
    native_missing=GPU_missing=0
    if limitations.exists():
        missing=read(limitations);native_missing=missing["native_missing_episodes"];GPU_missing=missing["GPU_early_consumed_batches"]
        write(PUB/"retention.json",dict(native_early_episode_arrays_unavailable=native_missing,native_early_rows_unavailable=missing.get("native_missing_rows"),GPU_early_consumed_rollouts_without_pending_arrays=GPU_missing,
            retained_receipts_and_latest_checkpoints=True,full_index=str(limitations),current_raw_store=str(ROOT/"retained")))
        paths.append(PUB/"retention.json")
    for name,file in milestones().items():
        if name in ("online_Q9","A0","A1","terminal","restore","backend","C","E","GPU_shape","CUR_block2","formal"):
            dest=PUB/(name+".json");shutil.copy2(file["path"],dest);paths.append(dest)
    A=read(ROOT/"A/A0-initial-parent.json");count=Counter()
    for chain in current["chains"]:
        group=chain["group"];paid=chain.get("paid",{})
        count[group]+=paid.get("students",paid.get("student",0))
    if final:
        j=read(ROOT/"F/formal.json");summary=f"原判公开正式完整成功 {j['public_success']}/{j['public_denominator']}。"
        blind=f"{j['heldout_success']}/{j['heldout_denominator']}" if j["heldout_opened"] else "NA，未开启"
        summary+=" 新保留集"+blind+"。"
    else:summary="d54 的 tmux 正在执行登记工作，正式评测待候选冻结。"
    line=f"截至 {current['as_of']}，原生低层已支付 {count['B']:,} 个学生决策，完整任务已支付 {count['D']:,} 个，隔离 GPU 低层已支付 {count['GPU']:,} 个。"
    text=f"## MM05 原生腿臂实训\n\n{summary} {line}\n\n72 案父点交叉选择了 {A['family']}，另做三次独立重载。原生学生依照 12 事件裁判执行，时间步为 2 ms。\n\n[实测报告](reports/MULTIMODAL_MM05_RESULTS.md) · [命令和恢复位置](results/multimodal/mm05_20261202/manifest.json)"
    for name in ("AGENTS.md","README.md","PROJECT_STATE.md","DAILY_WORK_LOG.md"):
        p=REPO/name;update_text(p,text);paths.append(p)
    p=REPO/"prompts/NEXT_RUN.txt"
    begin="MM05 运行交接\n"
    content=p.read_text()
    if begin not in content: p.write_text(begin+"先读 results/multimodal/mm05_20261202/manifest.json 和 reports/MULTIMODAL_MM05_RESULTS.md，据实际回执接续。\n\n"+content)
    paths.append(p)
    lines=["# MM05 腿臂开门实训",summary,line,"## 初始父点与失败学习",
      f"72 个整门组合案、3 次独立重载，三种子共同选中 {A['family']}。新 Q9 只收同一实际执行低层的学生数据，原工程教师转移只用于监督和合法起点。",
      "## 实付账本","|包|方法|种子|工作块|有效学生决策|实际学生子步|优化更新|","|---|---|---:|---|---:|---:|---|"]
    for x in current["chains"]:
        paid=x.get("paid",{});updates=x.get("updates",{k:v for k,v in paid.items() if k in ("bc","ppo")})
        lines.append(f"|{x['group']}|{x.get('method',x.get('variant','接触世界模型'))}|{x['seed']}|{x.get('block','—')}|{paid.get('students',paid.get('student','—'))}|{paid.get('student_substeps',paid.get('substeps','—'))}|{json.dumps(updates,ensure_ascii=False)}|")
    if final:
        lines+=["","## 冻结候选原判评测","","|方法|种子|公开完整成功|保留集完整成功|各顺序事件总数|首败分布|","|---|---:|---:|---:|---:|---|"]
        for rr in j["packages"]:
            a=rr["public"];h=rr["heldout"]
            lines.append(f"|{rr['method']}|{rr['seed']}|{a['success']}/{a['denominator']}|"+(f"{h['success']}/{h['denominator']}" if isinstance(h,dict) else "NA")+f"|{a['ordered_events']}|{json.dumps(a['failures'],ensure_ascii=False)}|")
    lines+=["","## 视频与恢复","","代表影片、轨迹与模型身份见视频索引。完整模型、优化器、采样队列、原生状态和原始数据保存在 d54 的 /root/autodl-tmp/mm05-20261202。",
            f"GPU 每 15 秒采样，本次截至统计点共有 {current['resource_windows']['samples']} 个资源样本。"]
    if (ROOT/"C/admission.json").exists():
        c=read(ROOT/"C/admission.json")
        ctext="，".join(f"{k} 为 {v['results']['base']['score']['ordered_events']}→{v['results']['memory']['score']['ordered_events']}" for k,v in c["seeds"].items())
        lines.extend(["", "## 因果记忆与世界模型","",f"C 每个方法和种子完成 4,000 次监督更新。8 案开发条件的顺序事件总数按 base→memory 计，{ctext}。"])
    if (ROOT/"E/touch-complete.json").exists():
        first_data=read(ROOT/"E/touch-complete.json")
        lines.extend(["","接触模型每种子完成 4,000 次 WM 和 600 次 bridge 更新。补采后得到 "+
            "、".join(str(len(q["anchors"])) for q in first_data["by_seed"])+" 个独立列账的学生首触锚点，供 H8 原生方向复核。补采发生在本次模型拟合之后。"])
    lines.extend(["","## 计算与数据保留","",f"首轮 64 环境形状用完 8,192 次决策尝试后未通过末步账目核验。大资产存于 d54。早期低层 {native_missing} 个回合的逐行数组和 GPU {GPU_missing} 个已消费批次的完整临时样本未保留，逐案回执与最新恢复包仍可用。"])
    if "valid_students_per_s" in current["resource_windows"]:
        perf=current["resource_windows"]
        lines.append(f"在连续 {perf['measured_window_s']:.0f} s 的已提交计数窗口，学生吞吐为 {perf['valid_students_per_s']:.1f} 决策/s，实际学生物理吞吐为 {perf['actual_student_substeps_per_s']:.1f} 子步/s，CPU 平均使用 {perf['CPU_busy_cores']:.1f} 核。")
    sample=PUB/"videos/handoff-selection.json"
    if sample.exists():
        example=read(sample)
        lines.extend(["","[先行训练原速视频](../"+example["video"]+")取自首轮三个种子的真实失败回合。首败为 "+example["reason"]+"，物理时长 "+f"{example['render']['physical_duration_s']:.2f} s。"])
    if final and (PUB/"final-ledger.json").exists():
        actual=read(PUB/"final-ledger.json")
        lines.extend(["","## 真实采样与增强分支","",
            f"各已消费工作块共保留 {actual['total_retained_student_decisions']:,} 个有效学生决策及 {actual['student_substeps']:,} 个学生物理子步。未确认的早期中断额外成本单列为 NA。",
            "", "|处理|准入|完成工作块|增强学生决策|共同对照决策|","|---|---|---:|---:|---:|"])
        for label,row in actual["enhancements"].items():
            lines.append(f"|{label}|{row['status']}|{row['blocks']}|{row['student_decisions'] if row['admitted'] else 'NA'}|{row['paired_control_decisions'] if row['admitted'] else 'NA'}|")
        lines.extend(["","## 原判顺序进展和停稳","",
            "下表依次为驶近、停稳、到达把手、抓取、开门、保持、释放、撤臂、释放后停稳、收臂、撤底盘、最终停稳。",
            "","|方法|划分|回合|各事件达成次数|最长连续停稳/s|终止站位误差 P95/m|","|---|---|---:|---|---:|---:|"])
        for row in actual["formal_physics"]:
            counts=" / ".join(map(str,row["event_reach"]))
            lines.append(f"|{row['method']}|{row['split']}|{row['cases']}|{counts}|{row['peak_settle_s']:.3f}|{row['terminal_station_m_p95']:.4f}|")
        lines.extend(["","各轮真实支撑载荷极值、失载时长、双指接触子步、每种子的训练与恢复成本及未执行项见[最终工作量账本](../results/multimodal/mm05_20261202/final-ledger.json)。代表片段的选片依据和原始轨迹见[视频索引](../results/multimodal/mm05_20261202/videos.json)。"])
    if (PUB/"acceleration.json").is_file():
        lines.extend(["","[D54 调度与生产吞吐](MM05_D54_THROUGHPUT_20261202.md)"])
    REPORT.write_text("\n\n".join(lines[:6])+"\n\n"+"\n".join(lines[6:])+"\n")
    paths.append(REPORT)
    return paths


def freeze():
    file=ROOT/"F/frozen.json"
    if file.exists():return read(file)
    record=[]
    for seed in SEEDS:
        highs,lows=candidates(seed);file0=ROOT/f"F/baseline/{seed}.json";write(file0,dict(identity=identity(highs["H9"],lows["old"],"H9")))
        record.append(dict(method="old-H9",seed=seed,checkpoint=str(file0),sha=digest(file0)))
        for method,stage in (("M05-BC","main"),("M05-RL","main"),("M05-CUR","main"),("M05-CUR-MEM","MEM"),("M05-CUR-WM","WM")):
            options=sorted((ROOT/f"D/{stage}/{method}/{seed}").glob("block*/result.json"))
            if not options:
                if stage=="main":raise ValueError(("missing mandatory candidate",method,seed))
                continue
            if stage=="main":
                confirmed=[p for p in options if read(ROOT/f"D/review/{method}/{p.parent.name}.json")["seeds"][str(seed)]["confirmed"]]
                best=max(confirmed,key=lambda p:rank(read(p)["development"])) if confirmed else options[0]
            else:best=max(options,key=lambda p:rank(read(p)["development"]))
            p=best.parent/"deploy.pt";record.append(dict(method=method,seed=seed,checkpoint=str(p),sha=digest(p),source=str(best)))
    write(file,record);return record


def first(which="first"):
    folder=ROOT/f"F/success/{which}-checks";folder.mkdir(parents=True,exist_ok=True)
    with (folder/"execution.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"published.json").exists():return
        return first_locked(which)


def first_locked(which):
    source=read(ROOT/f"F/success/{which}.json")
    dest=ROOT/f"F/success/{which}-checks";dest.mkdir(parents=True,exist_ok=True)
    policy=Path(source["checkpoint"]);original=Path(source["case"])
    first_signal=ROOT/"F/success/first.json"
    if which!="first" and first_signal.exists():
        earlier=read(first_signal)
        if earlier["case"]==source["case"] and earlier["sha256"]==source["sha256"]:
            # Both notifications can be queued in the same scheduler tick. Share the original
            # verification lock before paying any reloads or rendering a second identical film.
            first("first")
            other=ROOT/"F/success/first-checks"
            write(dest/"result.json",read(other/"result.json"))
            write(dest/"published.json",read(other/"published.json"))
            return
    from scripts.multimodal.mm03_videos import render
    video=PUB/f"videos/{which}-success-1080p25.mp4";video.parent.mkdir(parents=True,exist_ok=True)
    render(original,Path(source["episode"]),video,source["method"],False)
    if not reservation(which+"-success",7,first=True):raise ValueError("Shared first-success confirmation budget exhausted")
    rows=[]
    for k in range(3):
        rows+=evaluate(policy,dest/f"reload{k}",[(source["scene"],source["side"],source["goal"])],"first-reload",source["method"],1,"all")
    nom=evaluate(policy,dest/"four",conditions(["tr_nominal"]),"four-task",source["method"],3,"all")
    rec=dict(**source,successes=sum(x["success"] for x in rows),reloads=rows,four=nom,video=str(video),original_speed=True)
    write(dest/"result.json",rec);small=PUB/(which+"-success.json");write(small,rec)
    push("Publish first MM05 native student trajectory and independent reloads",[small,video,video.with_suffix(".json")],dest/"published.json")


def videos(frozen):
    from scripts.multimodal.mm03_videos import render
    table=[]
    for method in sorted({k["method"] for k in frozen}):
        for role in ("training","formal"):
            if role=="formal":files=sorted((ROOT/f"F/formal-cases/{method}").glob("*/*/[0-9][0-9][0-9]/result.json"))
            else:
                stage="main" if method in ("M05-BC","M05-RL","M05-CUR") else method.split("-")[-1]
                files=sorted((ROOT/f"D/{stage}/{method}").glob("*/block*/episodes/*/result.json"))
            rows=[(p,read(p)) for p in files if (p.parent/"episode/t.npy").is_file()]
            rows=[(p,r) for p,r in rows if r["origin"]=="frame0" and not r["teacher_steps"] and not r["truncated"]]
            if not rows:continue
            counts=Counter((r["first_failure"] or {}).get("reason") for _,r in rows if r["first_failure"])
            selected=[]
            if counts:
                reason=counts.most_common(1)[0][0];group=sorted(((r["physics_steps"],str(p),p) for p,r in rows if (r["first_failure"] or {}).get("reason")==reason))
                selected.append(("median-failure",group[(len(group)-1)//2][2]))
            selected.append(("deepest",max(rows,key=lambda item:(item[1]["ordered_event_count"],-item[1]["closest_station_m"]))[0]))
            successful=[p for p,r in rows if r["success"]]
            if successful:selected.append(("first-full",min(successful,key=lambda p:(p.stat().st_mtime_ns,str(p)))))
            picks={}
            for label,p in selected:picks.setdefault(p,[]).append(label)
            for p,labels in picks.items():
                label=labels[0];vid=PUB/f"videos/{method}-{role}-{label}.mp4";vid.parent.mkdir(parents=True,exist_ok=True)
                render(p,p.parent/"episode",vid,method+" "+role+" "+label,False)
                table.append(dict(method=method,role=role,selection=label,selection_rules=labels,path=str(vid.relative_to(REPO)),original_case=str(p),sha=digest(vid),metadata=str(vid.with_suffix(".json").relative_to(REPO))))
    write(PUB/"videos.json",table)
    return [PUB/"videos.json",*[REPO/x[k] for x in table for k in ("path","metadata")]]


def formal_package(args):
    candidate,role,scene_ids=args
    path=Path(candidate["checkpoint"])
    if digest(path)!=candidate["sha"]:raise ValueError("Frozen candidate digest mismatch")
    dest=ROOT/f"F/formal-cases/{candidate['method']}/{candidate['seed']}/{role}"
    rows=evaluate(path,dest,conditions(scene_ids),"formal" if role=="public" else "heldout",candidate["method"],9,"all")
    return candidate["sha"],score(rows)


def formal_partition(candidates,role,scene_ids):
    # Each immutable policy retains its own original nine-lane evaluation order and padded16 inference.
    # Two disjoint packages use the eighteen physical cores, independent of training and of each other.
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2,mp_context=mp.get_context("spawn")) as pool:
        return dict(pool.map(formal_package,[(c,role,list(scene_ids)) for c in candidates]))


def additional_public_confirmation(frozen):
    """Look for a reproducible later success if the first public success did not reproduce."""
    for c in frozen:
        if c["method"]=="old-H9":continue
        root=ROOT/f"F/formal-cases/{c['method']}/{c['seed']}/public"
        for case in sorted(root.glob("[0-9][0-9][0-9]/result.json")):
            row=read(case)
            if not row["success"] or row["origin"]!="frame0" or row["teacher_steps"]:continue
            cond=(row["scene"],row["side"],row["goal"])
            first_record=ROOT/"F/success/first-new-public-checks/result.json"
            if first_record.exists():
                old=read(first_record)
                if old["sha256"]==c["sha"] and tuple(old[k] for k in ("scene","side","goal"))==cond:continue
            key=signature([c["sha"],*cond])[:18]
            if not reservation("frozen-public-"+key,3):continue
            dest=ROOT/"F/success/frozen-confirmations"/key
            rows=[evaluate(c["checkpoint"],dest/f"reload{i}",[cond],"first-reload",c["method"],1,"all")[0] for i in range(3)]
            record=dict(candidate=c,case=str(case),reloads=rows,successes=sum(x["success"] for x in rows))
            write(dest/"result.json",record)
            if record["successes"]>=2:return dest/"result.json"
    return None


def final():
    frozen=freeze();rows=[]
    public=formal_partition(frozen,"public",PUBLIC)
    success=ROOT/"F/success/first-new-public.json"
    if success.exists() and not (success.parent/"first-new-public-checks/result.json").exists():first("first-new-public")
    conf=success.parent/"first-new-public-checks/result.json"
    opened=conf.exists() and read(conf)["successes"]>=2
    if not opened:
        other=additional_public_confirmation(frozen)
        if other:conf=other;opened=True
    if opened:
        sealed=REG.parent/"heldout_split.json"
        if digest(sealed)!=read(REG)["formal"]["heldout_sha256"]:raise ValueError("Sealed condition drift")
        scene_map={s["id"]:s for s in read(sealed)["scenes"]}
        gate=ROOT/"F/heldout-open.json"
        if not gate.exists():write(gate,dict(scenes=scene_map,candidates=frozen,verification=str(conf),opened=now()))
        elif read(gate)["candidates"]!=frozen:raise ValueError("One-time opening candidate mismatch")
    held=formal_partition(frozen,"heldout",scene_map) if opened else {}
    for c in frozen:rows.append(c|dict(public=public[c["sha"]],heldout=held.get(c["sha"],"NA")))
    write(ROOT/"F/formal.json",dict(packages=rows,public_success=sum(x["public"]["success"] for x in rows),
        public_denominator=sum(x["public"]["denominator"] for x in rows),heldout_opened=opened,
        heldout_success=sum(x["heldout"]["success"] for x in rows) if opened else None,heldout_denominator=16*len(rows) if opened else None))
    from scripts.multimodal.mm05_final_ledger import build as final_ledger
    actual=final_ledger(frozen)
    write(PUB/"final-ledger.json",actual)
    from scripts.multimodal.mm05_restore_audit import restore
    write(PUB/"final-restore.json",restore(frozen))
    paths=state_files(True)+videos(frozen)+[PUB/"final-ledger.json",PUB/"final-restore.json"]
    assets=[]
    for pattern in ("B/L05-*/*/block*/full.pt","C/*/*/full.pt","D/*/*/*/block*/full.pt","E/*/model.pt","F/GPU/*/block*/full.pt","D/bank/*/*.pkl"):
        for p in ROOT.glob(pattern):assets.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)))
    write(PUB/"recovery.json",assets);paths.append(PUB/"recovery.json")
    from scripts.multimodal.mm05_inventory import build
    inventory=build();write(PUB/"assets-inventory.json",inventory);paths.append(PUB/"assets-inventory.json")
    push("Publish MM05 native outcomes, original videos and restore identities",paths,ROOT/"F/published-final.json")


if __name__=="__main__":
    if sys.argv[1]=="final":final()
    elif sys.argv[1]=="first":first(sys.argv[2] if len(sys.argv)>2 else "first")
    elif sys.argv[1]=="snapshot":state_files()
    elif sys.argv[1]=="milestone":
        key=sys.argv[2]
        push("Publish MM05 "+key+" native training handoff",state_files(),ROOT/f"F/published-{key}.json")
