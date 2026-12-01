"""Publish compact physical results and paid work at registered D54 milestones."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from scripts.multimodal.mm03_launch import read,write,now

REPO=Path(__file__).resolve().parents[2]
PUB=REPO/"results/multimodal/mm04_20261201"
REPORT=REPO/"reports/MULTIMODAL_MM04_RESULTS.md"

def files(root,glob):
    return sorted(root.glob(glob))

def snapshot(root, *, detail=True):
    stats=read(root/"F/status.json")
    cases=[]
    physical={}
    for section,patterns in {
        "A_diagnostics":["A/B/diagnostics/*/result.json"],
        "B_reference":["B/reference/*/*/result.json","B/reference-v2.1/*/result.json"],
        "B_legacy":["B/legacy/seed*/*/result.json"],
        "B_training":["B/L-*/seed*/block*/episodes/*/result.json"],
        "B_evaluation":["B/L-*/seed*/block*/evaluation/*/result.json","B/review/*/block*/confirm/seed*/*/result.json"],
        "C_development":["C/*/seed*/development/*/result.json"],
        "D_training":["D/r59/*/seed*/block*/episodes/*/result.json","D/main/*/seed*/block*/episodes/*/result.json"],
        "D_evaluation":["D/*/*/seed*/block*/development/*/result.json","D/main/*/seed*/block*/regression/*/result.json"],
        "E_evaluation":["E/probe/*/seed*/block*/development/*/result.json"],
        "F_formal":["F/formal-run/B/formal/*/result.json"]}.items():
        total=0
        for pattern in patterns if detail else ():
            for f in files(root,pattern):
                x=read(f)
                steps=x.get("physics_steps",0)
                total+=steps
                events=x.get("events",[])
                failure=x.get("first_failure") or x.get("failure") or ""
                if isinstance(failure,dict): failure=failure.get("reason","")
                ident=x.get("origin") or x.get("source") or x.get("mode") or ""
                cases.append(dict(section=section,path=str(f),source=ident,method=x.get("method") or x.get("variant",""),
                        scene=x.get("scene",""),seed=x.get("seed",""),side=x.get("side",""),goal=x.get("goal",""),
                        events=x.get("ordered_event_count",len(events)),passed=x.get("success",x.get("passed","")),
                        teacher=x.get("teacher_intervals",x.get("teacher_steps","")),steps=steps,failure=failure))
        physical[section]=total
    warm={p.parent.name:read(p).get("bc_updates",0) for p in files(root,"B/warm/seed*/progress.json")}
    seq={str(p.parent.relative_to(root/"C")):read(p)["updates"] for p in files(root,"C/*/seed*/progress.json")}
    def tasks(pattern):
        return {str(p.parent.relative_to(root)):read(p) for p in files(root,pattern)}
    de=tasks("D/*/*/seed*/block*/actual.json")
    e=tasks("E/*/*/seed*/block*/actual.json")
    b=tasks("B/L-*/seed*/block*/progress.json")
    for f in files(root,"D/r59/r59/seed*/block0/warm.pt"):
        k=str(f.parent.relative_to(root))
        if k not in de:
            de[k]=dict(state="warm_checkpoint",updates=dict(critic_warm=2048),control_intervals=0)
    videos=[read(p) for p in files(root,"A/videos/*.json")]
    edu=[c for c in cases if c["section"]=="B_reference"]
    stage={s:sum(1 for c in cases if c["section"]==s) for s in physical}
    if not detail:
        stage["C_development"]=sum(1 for _ in root.glob("C/*/seed*/development/*/result.json"))
    return dict(as_of=now(),status=stats,paid_control_and_updates=dict(B_warm=warm,C_sequence=seq,B_closed_loop=b,D=de,E=e),
                physical_steps_from_case_receipts=physical,cases_per_partition=stage,local_reference=dict(cases=len(edu),
                passed=sum(c["passed"] is True for c in edu)),videos=videos,legacy_packages=len(read(root/"A/legacy-lock.json")),
                first_success=read(root/"F/first-success.json") or None,formal=read(root/"F/formal.json") or None,
                historical_best_single="MM03 r59 H9/1702 pull25 10/12, retreat_base timeout",
                hardware_motion_commands=0),cases

def milestone(x):
    a=x["paid_control_and_updates"]
    return [x["legacy_packages"],len(x["videos"]),sum(v==8000 for v in a["B_warm"].values()),
            sum(v==8000 for v in a["C_sequence"].values()),
            [k for k,v in a["B_closed_loop"].items() if v.get("bc_updates")==1024],
            [[k,min(1,v.get("episodes",0)),v.get("episodes",0)//64,v.get("state")=="completed"] for k,v in a["D"].items()],
            [k for k,v in a["E"].items() if v.get("state")=="completed"],
            x["cases_per_partition"]["C_development"]//24,bool(x["first_success"]),bool(x["formal"])]

def git(*args):
    return subprocess.check_output(["bash","scripts/multimodal/mm04_git.sh",*args],cwd=REPO,text=True).strip()

def publish(root,force=False):
    preview,_=snapshot(root,detail=False)
    mark=milestone(preview)
    previous=read(root/"F/published.json")
    if previous.get("milestone")==mark and not force:
        return
    x,cases=snapshot(root)
    mark=milestone(x)
    # Update the target forecast when branch gates change. Keep forecasts out
    # of the execution gates, including when the estimated finish moves later.
    gates=[str(p.relative_to(root)) for pattern in ("B/L-*/seed*/block*/result.json",
           "D/review/*/block*/review.json","E/admission.json","F/final-selection.json","F/formal.json")
           for p in sorted(root.glob(pattern))]
    version=root/"F/performance/forecast-gates.json"
    if read(version).get("gates")!=gates and not (root/"F/formal.json").exists():
        result=subprocess.run([os.sys.executable,"-m","scripts.multimodal.mm04_eta","--root",str(root)],
                              cwd=REPO,stdout=subprocess.DEVNULL)
        if result.returncode==0:write(version,dict(gates=gates))
    PUB.mkdir(exist_ok=True,parents=True)
    write(PUB/"status.json",x)
    for relative in ("A/legacy-lock.json","A/widths.json","A/repeatability.json","B/reference-motion.json","B/collector-performance.json",
                     "E/admission.json","F/final-selection.json","F/first-success.json",
                     "F/performance/eta-live.json","F/performance/production-comparison.json",
                     "F/performance/rollout-graph.json","F/performance/contact-reader.json","F/performance/d-model-cache.json",
                     "F/performance/round2-production-comparison.json","B/collector-performance-v2.json",
                     "F/performance/optimizer-parity/production.json","F/performance/round2-teacher/parity.json",
                     "F/performance/round2-prefix-exposures.json","resources/prefix-camera-v1/index.json",
                     "F/performance/round3-stream/approved.json","F/performance/round3-stream/recorder-parity.json",
                     "F/performance/round3-production-comparison.json","F/performance/round3-eval-model.json",
                     "F/performance/common-bc-early-seal-parity.json","F/performance/teacher-round3/qualification.json",
                     "F/performance/teacher-round3/live-receipt.json","resources/teacher-kernels/approved.json",
                     *[str(p.relative_to(root)) for p in sorted((root/"D/judge-performance").glob("*/approved.json"))]):
        artifact=root/relative
        if artifact.exists():
            write(PUB/relative,read(artifact))
    roster=PUB/"cases.csv"
    if cases:
        with roster.open("w",newline="",encoding="utf8") as target:
            writer=csv.DictWriter(target,fieldnames=list(cases[0]))
            writer.writeheader();writer.writerows(cases)
    a=x["paid_control_and_updates"]
    physical=x["physical_steps_from_case_receipts"]
    d_controls=sum(v.get("control_intervals",0) for v in a["D"].values())
    btotal=sum(a["B_warm"].values()); ctotal=sum(a["C_sequence"].values())
    evals=[c for c in cases if c["section"] in ("D_evaluation","C_development") and c["source"] in ("pure_frame0","frame0")]
    line=(f'{x["as_of"]} 北京时间。B 同父暖启 {btotal:,} 次，C 序列监督 {ctotal:,} 次；'
          f'D 训练账已结算 {d_controls:,} 个控制区间。已保留 {len(x["videos"])} 条历史原轨迹视频。')
    verdict=(f'从已有 C/D 开发逐案记录读到 {sum(c["passed"] is True for c in evals)}/{len(evals)} 个完整成功，'
             f'单案最多 {max([c["events"] for c in evals],default=0)}/12 个有序事件。' if evals else '尚待从初始状态开始的纯学生开发评测回执。')
    ref=x["local_reference"]
    motion=read(root/"B/reference-motion.json")
    compare=read(root/"A/repeatability.json")
    details=""
    if (root/"F/performance/eta-live.json").exists():
        details+="\n目标时间为北京时间 12 月 2 日 22:00。实际收束取决于登记的条件续段、独立确认、正式评测和发布。[按当前工作量估算](../results/multimodal/mm04_20261201/F/performance/eta-live.json) · [生产吞吐实测](../results/multimodal/mm04_20261201/F/performance/production-comparison.json)\n"
    if (root/"F/performance/round2-production-comparison.json").is_file():
        details+="\n[第二轮生产吞吐及资源实测](../results/multimodal/mm04_20261201/F/performance/round2-production-comparison.json) · [B 同权重轨迹对照](../results/multimodal/mm04_20261201/B/collector-performance-v2.json) · [优化更新数值复核](../results/multimodal/mm04_20261201/F/performance/optimizer-parity/production.json)\n"
    admission=read(root/"E/admission.json")
    if admission and not admission["admitted"]:
        details+="\nE 的有限配对已结束，H8 和 CF32 未达到已登记的接入条件。D 主矩阵继续 M-BC 与 M-RL，M-RL-WM 记为未执行。\n"
    if (root/"F/performance/round3-production-comparison.json").is_file():
        details+="\n[第三轮 D 原生采集实测](../results/multimodal/mm04_20261201/F/performance/round3-production-comparison.json) · [同一物理回合教师核对](../results/multimodal/mm04_20261201/F/performance/teacher-round3/live-receipt.json)\n"
    if motion:
        details+="\n局部工程参考实测（检查实际位移与转角）："+"、".join(f"{k} {v['passed']}/{v['total']}" for k,v in motion.items())+"。\n"
    if compare:
        details+="\n在 D54 的 r59 原条件，固定宽度 1 和 8 的三次独立执行分别得到 "+str([p["event_counts"] for p in compare["cases"][0]["pairs"] if p["widths"]==[1,8]])+"。完整轨迹的视频来自 MM03 保存状态。 [首处分歧逐案表](../results/multimodal/mm04_20261201/A/repeatability.json)\n"
    text=("# MM04 · D54 运行报告\n\n"+line+"\n\n"+verdict+
          details+'\n'
          'MM03 保持 r104 暂停。历史 r59 H9/1702 在一次 pull25 达到 10/12，首败为撤底盘。硬件运动命令为 0。\n\n'
          '## 结果和恢复\n\n'
          '- [详细计数和最近调度状态](../results/multimodal/mm04_20261201/status.json)\n'
          '- [已完成的逐案记录](../results/multimodal/mm04_20261201/cases.csv)\n'
          '- [运行清单和启动命令](../results/multimodal/mm04_20261201/manifest.json)\n\n'
          'D54 大资产根目录为 `/root/autodl-tmp/mm04-20261201`。每个回合的物理步、前缀身份和失败原因独立结算。'
          '状态文件另列优化器、模型、恢复分叉与在途任务，预留量不计入实付。\n')
    REPORT.write_text(text,encoding="utf8")
    meta=read(PUB/"manifest.json")
    meta.update(target_beijing="2026-12-02T22:00:00+08:00",forecast="F/performance/eta-live.json",
                target_controls_stopping=False,formal_native_slots=16,observed_throughput="F/performance/production-comparison.json")
    meta.update(last_readback=x["as_of"],status="formal_complete" if x["formal"] else "running",
        paid_and_status="status.json",cases="cases.csv",checkpoint_locations={k:v.get("checkpoint",str(root/k/"latest.pt")) for k,v in a["D"].items()},
        videos=[v["video"] for v in x["videos"]],blind_opened=(root/"F/formal-run/B/candidate_freeze.json").exists())
    write(PUB/"manifest.json",meta)
    state=REPO/"PROJECT_STATE.md"; old=state.read_text()
    start="<!-- mm04-live -->";end="<!-- /mm04-live -->"
    if start in old:old=old[:old.index(start)]+old[old.index(end)+len(end):].lstrip("\n")
    head,body=old.split("\n",1)
    state.write_text(head+"\n\n"+start+"\n## D54 · MM04 实际运行\n\n"+line+" "+verdict+
        " [运行报告](reports/MULTIMODAL_MM04_RESULTS.md)\n"+end+"\n\n"+body.lstrip("\n"))
    log=REPO/"DAILY_WORK_LOG.md"
    with log.open("a") as f:f.write("\n### "+x["as_of"][:16].replace("T"," ")+"｜D54 MM04 实测\n\n"+line+" "+verdict+"\n")
    paths=["PROJECT_STATE.md","DAILY_WORK_LOG.md",str(REPORT.relative_to(REPO)),str(PUB.relative_to(REPO))]
    git("add","--",*paths)
    git("commit","-m","Record D54 MM04 measured training and physical outcomes")
    head=git("rev-parse","HEAD")
    write(root/"F/publication-pending.json",dict(commit=head,milestone=mark))
    flush(root)

def flush(root):
    pending=root/"F/publication-pending.json"
    if not pending.exists():return
    entry=read(pending)
    git("push","origin","HEAD:main")
    try:
        remote=git("ls-remote","origin","refs/heads/main").split()[0]
        transport="AutoDL academic HTTPS"
    except subprocess.CalledProcessError:
        # An HTTP 503 from the academic proxy must not strand an already pushed
        # checkpoint. Read the same ref from the repository's authenticated push endpoint.
        endpoint=git("remote","get-url","--push","origin")
        remote=git("ls-remote",endpoint,"refs/heads/main").split()[0]
        transport="repository SSH endpoint"

    if remote!=entry["commit"]:raise RuntimeError("Remote readback changed: "+remote)
    write(root/"F/published.json",dict(**entry,verified=now(),readback_transport=transport))
    pending.unlink()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/root/autodl-tmp/mm04-20261201"))
    p.add_argument("--watch",action="store_true")
    a=p.parse_args()
    while True:
        try:
            flush(a.root)
            publish(a.root)
        except Exception as exc:
            print(now(),str(exc),flush=True)
            if not a.watch:raise
        if not a.watch:break
        if (a.root/"F/closed.json").is_file() and not (a.root/"F/publication-pending.json").exists():
            delivered=read(a.root/"F/published.json")
            if delivered.get("commit") and read(PUB/"manifest.json").get("status")=="formal_complete":
                write(a.root/"F/delivery.json",dict(commit=delivered["commit"],verified=delivered["verified"]))
                break
        time.sleep(60)

