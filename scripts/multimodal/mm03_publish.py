"""Publish completed MM03 milestones using the dedicated publication worktree."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from scripts.multimodal.mm03_first import deliver
from scripts.multimodal.mm03_launch import DEFAULT, alive, enqueue, read, review_holds_unit, write, now
from scripts.multimodal.mm03_report import OUT, REPORT, SLUG, snapshot


def command(*argv, repo, capture=True):
    env=os.environ.copy()
    # An optional project-scoped loopback forward only carries publication traffic.
    # Reconnecting the experiment on AutoDL also works when that desktop link is gone.
    route=read(DEFAULT/"publication/git_route.json")
    if route and route.get("url")=="socks5h://127.0.0.1:23768":
        with socket.socket() as probe:
            live=probe.connect_ex(("127.0.0.1",23768))==0
        if live:
            env.setdefault("HTTPS_PROXY",route["url"])
            env.setdefault("ALL_PROXY",route["url"])
        elif argv[0]=="git" and not env.get("HTTPS_PROXY"):
            argv=("git","-c","http.proxy=",*argv[1:])
    network=argv[0]=="gh" or any(arg in ("fetch","push") for arg in argv)
    output=subprocess.PIPE if capture else None
    try:
        return subprocess.run(argv,cwd=repo,env=env,check=True,text=True,stdout=output).stdout
    except subprocess.CalledProcessError:
        if not network or not Path("/etc/network_turbo").is_file():
            raise
    print(now(),"Retrying GitHub using the execution host's network_turbo service",flush=True)
    command_line=["bash","-c",'. /etc/network_turbo >/dev/null 2>&1 && exec "$@"',"mm03-github",*argv]
    return subprocess.run(command_line,cwd=repo,env=env,check=True,text=True,stdout=output).stdout


def git(repo,*args):
    return command("git","-c","http.version=HTTP/1.1","-c","credential.helper=",
                   "-c","credential.helper=!gh auth git-credential","-c","user.name=kaiwen123-yang",
                   "-c","user.email=kaiwen123-yang@users.noreply.github.com",*args,repo=repo).strip()


def recover_failed(root):
    """Retry from durable checkpoints and retain a repeated fault for inspection."""
    supervisor=read(root/"status/supervisor.json")
    queued=False
    for name in ("inference","B","C"):
        if review_holds_unit(root,name):
            continue
        rec=read(root/f"status/{name}.json")
        if rec.get("state")!="failed" or alive(rec):
            continue
        if name=="inference":
            if read(root/"service/rotation.json").get("stage") not in (None,"complete"):
                continue
            if all(read(root/f"status/{n}.json").get("state")=="complete" for n in ("A","B","C")):
                continue
        folder=root/"recovery"/name
        receipt=folder/f"attempt{rec['attempt']:03d}.json"
        if receipt.exists():
            continue
        if name=="C":
            cur=read(root/"C/current.json")
            stage=[cur.get(k) for k in ("stage","variant","seed")]
        elif name=="B":
            cur=read(root/"B/physical_progress.json")
            stage=[cur.get("partition"),cur.get("cases_done"),len(list((root/"B").glob("rounds/*/*/seed*/*/receipt.json")))]
        else:
            stage=[]
        key=[rec.get("git_commit"),stage]
        earlier=[read(p) for p in folder.glob("attempt*.json")]
        retry=sum(r.get("key")==key and r.get("queued") is True for r in earlier)<2
        write(receipt,dict(unit=name,attempt=rec["attempt"],key=key,queued=retry,at=now(),
                           log=rec["log"],source_exit=rec.get("exit_code")))
        if retry:
            enqueue(root,name)
            queued=True
    if queued and not alive(supervisor):
        subprocess.Popen(["bash","scripts/multimodal/mm03_session.sh",str(root)],cwd=Path(__file__).resolve().parents[2])


def reached(root):
    milestones=[]
    started=read(root/"launch_config.json").get("created_beijing","")[:10]
    if started and started!=now()[:10] and not (root/"B/completion.json").is_file():
        milestones.append(now()[:10]+" 跨日运行记录")
    complete_episodes=(root/"A/channel_results.json").is_file() and (root/"B/teacher_cases.json").is_file()
    if complete_episodes and (root/"videos/mm02/index.json").is_file():
        milestones.append("44 案干预与 96 条完整教师")
    if len(read(root/"videos/mm03/examples.json").get("videos",[]))>=3:
        milestones.append("完整教师与同条件高层学生录像")
    for block in range(3):
        if all((root/f"A/low/seed{seed}/block{block}/train_result.json").is_file() for seed in (1701,1702,1703)):
            milestones.append(f"L16 第 {block} 个训练块")
    if (root/"A/completion.json").is_file():
        milestones.append("L16 工程评测完成")
    if (root/"B/warm/H9/seed1703/receipt.json").is_file():
        milestones.append("高层预热完成")
    for variant in ("C32G","CF32"):
        if all((root/f"C/{variant}/seed{seed}/short_recovery.json").is_file() for seed in (1701,1702,1703)):
            milestones.append(variant+" 同父对照完成")
    if (root/"C/selection.json").is_file():
        milestones.append("C 候选冻结")
    for block in sorted((root/"B/rounds").glob("r*/block.json")):
        milestones.append(block.parent.name+" 工作块")
    if (root/"videos/mm03/first_student_full_1080p.json").exists():
        milestones.append("首次纯学习完整成功视频")
    if (root/"videos/mm03/independent_reloads.json").exists():
        milestones.append("首次纯学习完整成功及独立重载")
    if (root/"B/candidate_freeze.json").exists():
        milestones.append("主方法候选冻结")
    if (root/"B/completion.json").exists() and (root/"C/selection.json").exists() and (root/"A/completion.json").exists():
        milestones.append("正式评测结案")
    if read(root/"storage/cold_archive.json").get("complete"):
        milestones.append("已完成阶段的历史原件归档与训练回放复核")
    if (root/"performance/20261127-mapped-seeds/decision.json").is_file():
        milestones.append("共享相机数据与种子并发实测")
    if (root/"performance/20261127-cf-transfer/decision.json").is_file():
        milestones.append("CF32 传输与 H7 预取实测")
    if (root/"performance/20261127-phase-slots/forecast.json").is_file():
        milestones.append("第27轮分阶段显存预留与三种子实测")
    if (root/"performance/20261127-ordinary-queue/summary.json").is_file():
        milestones.append("第28轮普通采集并发与物理回放显存实测")
    if (root/"performance/20261128-tail-scoring/decision.json").is_file() and (root/"performance/20261128-host-rows/loader_decision.json").is_file():
        milestones.append("第44轮物理评测提速与完整训练表核验")
    if (root/"performance/20261128-host-rows/r45_decision.json").is_file():
        milestones.append("第45轮双种子与三种子真物理配对复测")
    if (root/"performance/20261128-streamed-replay/r58_round_result.json").is_file():
        milestones.append("第58轮训练吞吐与完整轮次核验")
    if (root/"performance/20261129-native-width/round_result.json").is_file():
        milestones.append("第70轮宽度受限的三种子实训与整轮完成时间")
    if (root/"performance/20261129-native-width/cache_decision.json").is_file():
        milestones.append("世界模型冻结曝光特征的生产对照")
    if (root/"performance/20261129-native-width/gpu_overlap_decision.json").is_file():
        milestones.append("第71轮排队种子提前监督训练实测")
    if (root/"performance/20261130-bridge-exposures/production.json").is_file():
        milestones.append("第96轮视觉桥曝光输入与实训耗时")
    if (root/"storage/batch_20261130.json").is_file():
        milestones.append("11月30日H盘历史过程归档与续训核验")
    review=read(root/"B/review_pause.json")
    if review.get("state")=="paused" and read(root/"status/B.json").get("state")=="paused":
        milestones.append(f"第{review['after_round']}轮暂停检查")
    return milestones


def finish_pending(root,repo):
    pending=root/"publication/pending.json"
    record=read(pending)
    if not record:
        return
    # A concurrent normal push is integrated without rewriting that remote history.
    git(repo,"fetch","-q","origin","main")
    ahead=git(repo,"rev-list","--left-right","--count","origin/main...HEAD").split()
    if int(ahead[0]):
        git(repo,"rebase","origin/main")
    git(repo,"push","origin","HEAD:refs/heads/main")
    fixed=git(repo,"rev-parse","HEAD")
    back=command("gh","api",f"repos/{SLUG}/git/commits/{fixed}","--jq",".sha",repo=repo).strip()
    if fixed!=back:
        raise RuntimeError("GitHub fixed-commit readback disagrees")
    prev=read(root/"publication/published.json")
    prev.update({name:fixed for name in record["names"]})
    write(root/"publication/published.json",prev)
    write(root/f"publication/commits/{fixed}.json",dict(commit=fixed,names=record["names"],verified_beijing=now()))
    pending.unlink()
    print(now(),"Published",fixed,record["names"],flush=True)


def publish(root,repo,extra=None):
    (root/"publication").mkdir(exist_ok=True)
    with (root/"publication/publish.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        review=read(root/"B/review_pause.json")
        if review.get("state")=="paused":
            from scripts.multimodal.mm03_review_results import materialize_review
            materialize_review(root,review["after_round"])
        finish_pending(root,repo)
        names=[x for x in reached(root) if x not in read(root/"publication/published.json")]
        if extra and extra not in read(root/"publication/published.json"):
            names.append(extra)
        if not names:
            return
        if git(repo,"status","--porcelain","--",str(OUT),str(REPORT),"PROJECT_STATE.md","DAILY_WORK_LOG.md"):
            raise RuntimeError("Publication worktree has an unfinished edit; inspect before reusing")
        git(repo,"fetch","-q","origin","main")
        git(repo,"merge","--ff-only","origin/main")
        snapshot(root,repo,"、".join(names))
        git(repo,"add","--sparse","--",str(OUT),str(REPORT),"PROJECT_STATE.md","DAILY_WORK_LOG.md")
        git(repo,"diff","--cached","--check")
        git(repo,"commit","-m","Record MM03 physical evidence: "+"; ".join(names))
        write(root/"publication/pending.json",dict(names=names,local_commit=git(repo,"rev-parse","HEAD"),at=now()))
        finish_pending(root,repo)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("watch","once"))
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--repo",type=Path,default=Path("/root/autodl-tmp/dog-and-arm-mm03-publish"))
    p.add_argument("--milestone")
    a=p.parse_args()
    if a.action=="once":
        from scripts.multimodal.mm03_resources import update
        if not review_holds_unit(a.root,"inference"):
            update(a.root)
            deliver(a.root)
        publish(a.root,a.repo,a.milestone)
        return
    (a.root/"publication").mkdir(exist_ok=True)
    with (a.root/"publication/watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        last_attempt=0.
        modules=[Path(__file__).with_name(s) for s in ("mm03_publish.py","mm03_report.py","mm03_resources.py","mm03_first.py","mm03_videos.py")]
        version=[p.stat().st_mtime_ns for p in modules]
        while True:
            try:
                if version!=[p.stat().st_mtime_ns for p in modules]:
                    os.execv(sys.executable,[sys.executable,"-u","-m","scripts.multimodal.mm03_publish",*sys.argv[1:]])
                if review_holds_unit(a.root,"inference"):
                    if time.monotonic()-last_attempt>35:
                        last_attempt=time.monotonic()
                        publish(a.root,a.repo)
                    time.sleep(5)
                    continue
                from scripts.multimodal.mm03_resources import update
                update(a.root)
                recover_failed(a.root)
                success = deliver(a.root,video_only=True)
                if (a.root/"B/formal_cases.json").is_file() and not read(a.root/"videos/mm03/examples.json").get("formal_cases_complete"):
                    from scripts.multimodal.mm03_videos import task_examples
                    task_examples(a.root)
                if time.monotonic()-last_attempt>35:
                    last_attempt=time.monotonic()
                    publish(a.root,a.repo)
                if success:
                    deliver(a.root)
                if "正式评测结案" in read(a.root/"publication/published.json"):
                    return
            except Exception as exc:
                write(a.root/"publication/last_error.json",dict(at=now(),error=repr(exc)))
                traceback.print_exc()
            time.sleep(5)


if __name__=="__main__":
    main()
