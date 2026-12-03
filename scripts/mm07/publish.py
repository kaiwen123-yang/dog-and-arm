"""Normal fast-forward publication from an isolated index, with remote commit, tree and result readback."""
import collections
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from scripts.mm07.common import OLD,ROOT,REG,now,read,write,digest,signature
from scripts.mm07.budget import report
W=Path("/root/autodl-tmp/dog-and-arm-mm07")
DEST="results/multimodal/mm07_20261203"
REPORT="reports/MM07_PRECISION_RESULTS_20261203.md"
START="<!-- mm07-live-start -->";END="<!-- mm07-live-end -->"
SESSION=REG["session_proposal"]
def git(*args,env=None,input=None,ok=True):
    return subprocess.run(["git","-c","core.sparseCheckout=false",*args],cwd=W,env=env,input=input,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=ok)
def val(*args):return git(*args).stdout.decode().strip()
def ancestors(a,b):return git("merge-base","--is-ancestor",a,b,ok=False).returncode==0
def splice_tree(tree,changes):
    # Manipulate only touched trees. read-tree on a sparse promisor can prefetch unrelated historic media.
    grouped={}
    for path,obj in changes.items():
        first,_,rest=path.partition("/")
        if rest:grouped.setdefault(first,{})[rest]=obj
        else:grouped[first]=obj
    entries={}
    if tree:
        for row in git("ls-tree","-z",tree).stdout.split(b"\0"):
            if row:
                fields,name=row.split(b"\t",1);entries[name.decode()]=fields.decode()
    for name,item in grouped.items():
        if isinstance(item,dict):
            src=entries.get(name,"").split()
            obj=splice_tree(src[-1] if src else None,item)
            entries[name]="040000 tree "+obj
        elif isinstance(item,tuple):entries[name]=item[0]+" blob "+item[1]
        else:entries[name]="100644 blob "+item
    raw=b"".join((fields+"\t"+name).encode()+b"\0" for name,fields in entries.items())
    return git("mktree","--missing","-z",input=raw).stdout.decode().strip()
def section(original,body):
    text=original.decode()
    if START in text:text=text[:text.index(START)]+text[text.index(END)+len(END):].lstrip("\n")
    top,sep,tail=text.partition("\n")
    return (top+"\n\n"+START+"\n"+body+"\n"+END+"\n\n"+tail.lstrip("\n")).encode()
def encode(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
def states():
    data=read(ROOT/"data/base.json");led=report()
    panels={};cases={};seen=set()
    for p in sorted((ROOT/"runs").rglob("result.json")):
        if p.parent.name=="captured":continue
        r=read(p)
        if r.get("source_revision"):
            keep=("id","role","controller","policy","actor_sha","side","goal","origin","split","inherited_events","suffix_events","frame0_full",
                  "conditioned_grip","success","ordered_event_count","first_failure","events","paid_decisions","paid_substeps","data_source",
                  "source_revision","criterion_sha","dev_functional_success","physical_quality","navigation","actual_hardware_commands")
            cases[str(p.relative_to(ROOT))]={k:r.get(k) for k in keep}
    for p in sorted((ROOT/"suites").rglob("complete.json")):
        r=read(p);panels[str(p.parent.relative_to(ROOT/"suites"))]={k:v for k,v in r.items() if k!="cases"}|dict(source=str(p),sha256=digest(p))
    learners={}
    for d in [*sorted((ROOT/"L2").glob("*/*")),*sorted((ROOT/"L3").glob("E?"))]:
        if (d/"progress.json").is_file():
            last=read(d/"progress.json");du=read(d/"durable.json") if (d/"durable.json").exists() else None
            learners[str(d.relative_to(ROOT))]=dict(latest=last,full_recovery=du,rungs=[read(f) for f in sorted(d.glob("rung-*.json"))])
    first={p.parent.name:read(p) for p in (ROOT/"first").glob("*/source.json")}
    vids={v.name:read(v) for v in (ROOT/"videos").glob("*.json") if v.with_suffix(".mp4").is_file()}
    return data,led,learners,panels,cases,first,vids

def publish(force=False):
    (ROOT/"F").mkdir(exist_ok=True)
    with (ROOT/"F/publication.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        data,led,learn,panels,cases,first,vids=states()
        head=val("rev-parse","refs/heads/codex/mm07-precision")
        statuses=read(ROOT/"F/queue.json") if (ROOT/"F/queue.json").is_file() else {}
        done=(ROOT/"F/complete.json").is_file()
        marks=dict(code=head,rungs={k:len(v["rungs"]) for k,v in learn.items()},panels=sorted(panels),video=sorted(vids),first=first,
            warp=(ROOT/"L6/windows.json").exists(),calibration=(ROOT/"development_criterion/criterion.json").exists(),
            faults=sorted(p.name for p in (ROOT/"faults").glob("*.json")),gates=sorted(p.name for p in (ROOT/"gates").glob("*.json")),complete=done)
        prev=read(ROOT/"F/published.json") if (ROOT/"F/published.json").is_file() else {}
        if signature(marks)==prev.get("milestone") and not force:return
        git("fetch","--no-tags","--filter=blob:none","origin","refs/heads/main:refs/remotes/origin/main")
        remote=val("rev-parse","refs/remotes/origin/main")
        if ancestors(remote,head):base=head;parents=[head]
        elif ancestors(head,remote):base=remote;parents=[remote]
        else:
            ancestor=val("merge-base",remote,head)
            names=git("diff","--no-renames","--name-only","-z",ancestor,head).stdout.split(b"\0")
            additions={}
            for raw in names:
                if not raw:continue
                path=raw.decode();before=val("ls-tree",ancestor,"--",path);after=val("ls-tree",head,"--",path);current=val("ls-tree",remote,"--",path)
                if current not in (before,after):
                    known_mode_loss=path=="scripts/mm07/session.sh" and before.startswith("100755 ") and current==before.replace("100755 ","100644 ",1)
                    if not known_mode_loss:raise RuntimeError("Concurrent source change needs a true merge: "+path)
                if not after:raise RuntimeError("Unexpected scientific source deletion: "+path)
                additions[path]=(after.split()[0],after.split()[2])
            base=splice_tree(val("rev-parse",remote+"^{tree}"),additions);parents=[remote,head]
        always=read(ROOT/"identity.json")
        public_id={k:always[k] for k in ("run_id","hostname","owner","at","plan_commit","registration_sha256","formal","worktree","root","session","old_publisher","obs_publisher","legacy_tests","legacy_conditional","cpu_max","gpu_before","hardware_commands")}
        stamp=now();manifest=dict(identity=public_id,at=stamp,code=head,tmux=SESSION,launcher="bash scripts/mm07/session.sh" if (W/"scripts/mm07/session.sh").exists() else None,
            components={p.stem:read(p) for p in (ROOT/"components").glob("*.json")},draw_panels=read(ROOT/"splits/lock.json"),dataset={k:data[k] for k in ("sha256","teacher","dagger","rows","valid")},
            offline_members=str(ROOT/"data/base.json"),native_run=str(ROOT/"runs"),physics_backend=REG["formal"],learner_results=learn,closest_current_first=first,
            automated_job_status=statuses,complete=done,real_motion_commands=0)
        table=["| 策略和面板 | 案例 | 驶近 | 停稳 | 从头完整 |","|---|---:|---:|---:|---:|"]
        for name,p in sorted(panels.items()):
            if p["kind"]=="panel" and not p["opts"].get("conditioned"):table.append(f"| {name} | {p['n']} | {p['reached']} | {p['settled']} | {p['full']} |")
        brief="\n".join(table)
        links=f"[运行清单](../{DEST}/manifest.json) · [预算](../{DEST}/budget.json) · [逐案](../{DEST}/cases.jsonl) · [视频](../{DEST}/videos)"
        heading="MM07 精确控制实验已结案" if done else "MM07 精确控制实验正在 D54 运行"
        summary=f"## {heading}\n\n北京时间 {stamp}。固定登记提交 {always['plan_commit'][:12]}，实际原生控制周期 20 ms，MuJoCo 3.3.0 每 2 ms 执行原 12 事件裁判。硬件运动命令为 0。\n\n{brief}\n\n[MM07 实测报告]({REPORT}) · [后台、冻结组件和检查点]({DEST}/manifest.json)"
        desc=f"# {heading}\n\n北京时间 {stamp}。保留原 12 事件裁判。以下为各策略独立开发面板，从头开始。\n\n{brief}\n\n{links}\n\n各恢复入口、条件抓持与 2×2 混合控制见逐案的 origin、inherited_events 与 suffix_events 字段。正式新测试、视觉、残差 RL 及世界模型的未执行成绩为 NA。可达域校准前功能评分为 NA。\n\n使用 512 条既有教师、1,536 条既有 DAgger 训练轨迹，注册池 {data['rows']:,} 个时间步。新采样及未留存上界见预算，完整数组、策略和优化器保存在 D54。\n\n"
        if manifest["launcher"]:desc+=f"`ssh d54 'cd {W} && bash scripts/mm07/session.sh status'`\n\n`ssh d54 'cd {W} && bash scripts/mm07/session.sh resume'`\n"
        entries={f"{DEST}/manifest.json":encode(manifest),f"{DEST}/budget.json":encode(led),f"{DEST}/panels.json":encode(panels),
            f"{DEST}/cases.jsonl":("".join(json.dumps({"source":path,**row},ensure_ascii=False)+"\n" for path,row in cases.items())).encode(),
            f"{DEST}/checks/legacy_normalization.json":(ROOT/"checks/legacy_normalization.json").read_bytes(),REPORT:desc.encode()}
        for file in [ROOT/"checks/causal.json",ROOT/"L3/members.json",ROOT/"L6/windows.json",ROOT/"development_criterion/criterion.json",ROOT/"resources/timeseries.jsonl",ROOT/"F/assets.json",ROOT/"F/complete.json"]:
            if file.is_file():entries[f"{DEST}/"+str(file.relative_to(ROOT))]=file.read_bytes()
        for pat in ("first/*/*.json","gates/*.json","faults/*.json","development_criterion/*/domain.json"):
            for file in ROOT.glob(pat):entries[f"{DEST}/"+str(file.relative_to(ROOT))]=file.read_bytes()
        for name,v in vids.items():
            f=ROOT/"videos"/name
            entries[f"{DEST}/videos/{name}"]=f.read_bytes()
            entries[f"{DEST}/videos/{f.with_suffix('.mp4').name}"]=f.with_suffix(".mp4")
        for fn in ("AGENTS.md","PROJECT_STATE.md","DAILY_WORK_LOG.md","prompts/NEXT_RUN.txt"):
            initial=git("show",base+":"+fn).stdout
            if fn.endswith(".txt"):
                ins=f"{heading}。执行登记 {always['plan_commit']}。\n最新现场与启动恢复入口见 {DEST}/manifest.json 和 {REPORT}。\n\n"
                entries[fn]=(ins.encode()+initial) if not initial.startswith(heading.encode()) else initial
            else:
                body=summary
                if fn=="DAILY_WORK_LOG.md":
                    prior=initial.decode()
                    if START in prior:
                        old=prior.split(START,1)[1].split(END,1)[0].strip()
                        body=old+"\n\n"+f"{stamp} 已保留 {len(cases)} 份逐案、{len(panels)} 个面板、{len(vids)} 部核验视频。"+f" [预算和模型]({DEST}/manifest.json)"
                entries[fn]=section(initial,body)
        ix=ROOT/"F"/f"publish-{os.getpid()}.index"
        env=dict(os.environ,GIT_INDEX_FILE=str(ix))
        try:
            objects={}
            for name,content in entries.items():
                objects[name]=val("hash-object","-w",str(content)) if isinstance(content,Path) else git("hash-object","-w","--stdin",input=content).stdout.decode().strip()
            tree=splice_tree(val("rev-parse",base+"^{tree}"),objects)
            args=["commit-tree",tree]
            for parent in parents:args+=["-p",parent]
            new=git(*args,input=f"MM07 D54: {len(cases)} retained native cases and {len(vids)} verified videos\n".encode()).stdout.decode().strip()
            git("push","origin",new+":refs/heads/main")
            ref=val("ls-remote","origin","refs/heads/main").split()[0]
            git("fetch","--no-tags","--filter=blob:none","origin","refs/heads/main:refs/remotes/origin/main")
            if not ancestors(new,val("rev-parse","origin/main")) or val("rev-parse",new+"^{tree}")!=tree:raise RuntimeError("Remote ancestry/tree readback failed")
            result=val("rev-parse",new+":"+DEST)
            if not result or (ref!=new and not ancestors(new,ref)):raise RuntimeError("Remote result readback failed")
            write(ROOT/"F/published.json",dict(at=now(),commit=new,tree=tree,result_tree=result,remote_tip=ref,code=head,milestone=signature(marks),
                                              verified=True,cases=len(cases),panels=len(panels),videos=len(vids)))
        finally:ix.unlink(missing_ok=True)
if __name__=="__main__":
    import sys
    if "watch" not in sys.argv:publish(True)
    else:
        while True:
            try:
                publish()
                if (ROOT/"F/complete.json").exists():break
            except Exception as exc:
                print(now(),repr(exc),getattr(exc,"stderr",b"").decode(errors="replace")[:1200],flush=True)
            time.sleep(30)
