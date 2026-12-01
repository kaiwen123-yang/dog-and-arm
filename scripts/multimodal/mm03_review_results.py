"""Prepare a review of one completed MM03 work block using the original trial receipts."""
from collections import Counter
import csv
import fcntl
import hashlib
import io
from pathlib import Path

from scripts.multimodal.mm03_b import SEEDS, TASKS
from scripts.multimodal.mm03_b_rounds import DEV, DISCLOSED, round_dir
from scripts.multimodal.mm03_launch import read, write


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_text(path, value):
    temporary = path.with_suffix(path.suffix+".part")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    temporary.replace(path)


def tally(rows):
    counts = Counter(row["ordered_event_count"] for row in rows)
    failures = Counter((row.get("first_failure") or {}).get("reason","unknown")
                       for row in rows if not row["success"])
    return dict(cases=len(rows), success=sum(row["success"] for row in rows),
                most_events=max(counts,default=0), ordered_events=dict(sorted(counts.items())),
                first_failures=dict(failures.most_common()))


def inspect_work_block(root, number, destination):
    directory = round_dir(root,number)
    block = read(directory/"block.json")
    if block.get("round") != number or not block.get("matched"):
        raise ValueError("A completed work-block decision is required")
    stem = f"MM03-r{number}"
    destination.mkdir(parents=True,exist_ok=True)
    group_rows = []
    measurements = []
    by_partition = {"development": [], "regression": []}
    matched = {(d["method"],d["seed"]):d for d in block["matched"]}
    if set(seed for _,seed in matched) != set(SEEDS):
        raise ValueError("The work-block decision is missing training seeds")
    for method,seed in matched:
        folder = directory / method / f"seed{seed}"
        stages = {name:read(folder/name/"receipt.json") for name in ("bc","bridge","paired")}
        expected = {"bc":2048,"bridge":600,"paired":512}
        if any(row.get("retained") != expected[name] or row["paid"] < row["retained"] for name,row in stages.items()):
            raise ValueError(f"Incomplete {method} seed {seed} training receipts")
        paired = stages["paired"]
        for name in ("full","deploy"):
            if Path(paired[name]) != folder/"paired"/(name+".pt") or checksum(Path(paired[name])) != paired[name+"_sha256"]:
                raise ValueError(f"The saved {method} seed {seed} {name} package differs from its receipt")
        group = dict(method=method,seed=seed,
                     checkpoint={k:paired[k] for k in ("full","full_sha256","deploy","deploy_sha256")},
                     updates={k:{"paid":v["paid"],"retained":v["retained"]} for k,v in stages.items()})
        for part,scenes in (("development",DEV),("regression",DISCLOSED)):
            rows = read(folder/(part+".json"))
            expected_keys = {(scene,side,goal) for scene in scenes for side,goal in TASKS}
            if not isinstance(rows,list) or len(rows)!=len(expected_keys) or {(x["scene"],x["side"],x["goal"]) for x in rows}!=expected_keys:
                raise ValueError(f"Incomplete {part} coverage for {method} seed {seed}")
            for row in rows:
                case = directory/part/row["id"]/"result.json"
                original = read(case)
                if (row != original or row["round"]!=number or row["method"]!=method or row["seed"]!=seed
                        or row["checkpoint"]!=paired["deploy"] or row["mode"]!="pure"
                        or row["teacher_steps"]!=0 or row["teacher_substeps"]!=0):
                    raise ValueError(f"Case identity or teacher count differs for {case}")
                first = row.get("first_failure") or {}
                measurements.append(dict(partition=part,method=method,seed=seed,scene=row["scene"],
                    side=row["side"],goal_deg=row["goal"],success=int(row["success"]),ordered_events=row["ordered_event_count"],
                    events=" / ".join(event["phase"] for event in row["events"]),max_hinge_deg=row["maximum_hinge_deg"],
                    first_failure=first.get("reason",""),teacher_steps=row["teacher_steps"],
                    teacher_substeps=row["teacher_substeps"],case_id=row["id"],case_file=str(case),
                    deploy_sha256=paired["deploy_sha256"]))
            group[part] = tally(rows)
            by_partition[part].extend(rows)
        group_rows.append(group)
    collection = read(directory/"collection_complete.json")
    collected = [read(f) for f in sorted((directory/"collect").glob("*/result.json"))]
    if len(collected)!=collection["planned_cases"] or len(collected)!=collection["recorded"]:
        raise ValueError("Collection count differs from the receipt")
    pure = [x for x in collected if x["mode"]=="pure" and x["teacher_steps"]==0 and x["teacher_substeps"]==0]
    if len(pure) != collection["frame0"]:
        raise ValueError("Collection teacher counts differ from the receipt")
    selection = {"collection_zero_teacher":tally(pure),"collection_prefix_count":collection["prefixes"]}
    selection.update({k:tally(v) for k,v in by_partition.items()})
    for tag,rr in (("development",by_partition["development"]),("regression",by_partition["regression"])):
        best = max(rr,key=lambda x:(x["ordered_event_count"],x["success"],x["maximum_hinge_deg"]))
        selection[tag]["best_case"] = dict(id=best["id"],method=best["method"],seed=best["seed"],side=best["side"],
            goal_deg=best["goal"],ordered_events=best["ordered_event_count"],max_hinge_deg=best["maximum_hinge_deg"],
            reason=(best.get("first_failure") or {}).get("reason"))
    wm = {str(seed):read(directory/"wm"/f"seed{seed}"/"receipt.json") for seed in SEEDS}
    if any(v.get("retained")!=1000 or v["paid"]<v["retained"] for v in wm.values()):
        raise ValueError("A world model receipt is incomplete")
    comparisons = []
    for method,seed in matched:
        previous = read(round_dir(root,number-4)/method/f"seed{seed}"/"development.json")
        if not previous:
            continue
        for earlier in previous:
            new = next(x for x in by_partition["development"] if (x["method"],x["seed"],x["scene"],x["side"],x["goal"])==
                       (method,seed,earlier["scene"],earlier["side"],earlier["goal"]))
            if earlier["ordered_event_count"] != new["ordered_event_count"]:
                comparisons.append(dict(method=method,seed=seed,scene=new["scene"],side=new["side"],goal_deg=new["goal"],
                    previous_events=earlier["ordered_event_count"],current_events=new["ordered_event_count"]))
    review = dict(round=number,reference_round=number-4,collection_cases=len(collected),
                  world_model_updates={k:{"paid":v["paid"],"retained":v["retained"]} for k,v in wm.items()},
                  groups=group_rows,results=selection,matched_changes=comparisons,block=block,
                  formal_cases=len(list((root/"B/formal").glob("*/result.json"))),pause=read(directory/"review_pause.json"))
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text,fieldnames=list(measurements[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(measurements)
    write_text(destination/(stem+"-cases.csv"),csv_text.getvalue())
    dv,rg = selection["development"],selection["regression"]
    lines = [f"# MM03 第 {number} 轮成果","",
        f"开发集全程零教师完整成功 **{dv['success']}/{dv['cases']}**，最多完成 {dv['most_events']}/12 个有序事件。公开回归完整成功 **{rg['success']}/{rg['cases']}**，最多 {rg['most_events']}/12。两套结果分别按登记场景统计，公开回归包含开发集的两种场景。","",
        f"本轮采集 {len(collected)} 案，其中 {len(pure)} 案从第 0 帧起全程零教师，完整成功 {selection['collection_zero_teacher']['success']} 案。另有 {collection['prefixes']} 案使用登记的教师前缀。","",
        "| 方法 | 种子 | 开发成功 | 开发最多事件 | 公开回归成功 | 公开回归最多事件 |",
        "|---|---:|---:|---:|---:|---:|"]
    for g in group_rows:
        d,v=g["development"],g["regression"]
        lines.append(f"| {g['method']} | {g['seed']} | {d['success']}/{d['cases']} | {d['most_events']}/12 | {v['success']}/{v['cases']} | {v['most_events']}/12 |")
    lines.extend(["","## 与上一工作块的对比",""])
    winners = [x for x in block["matched"] if x["progress"]]
    if winners:
        for x in winners:
            names = "、".join(("拉门" if side=="pull" else "推门")+f" {goal}°" for side,goal in x["improved_tasks"])
            lines.append(f"- {x['method']} 种子 {x['seed']} 达到进展判据。"+(f"事件数提高的任务为{names}。" if names else "完整成功数提高。"))
    else:
        lines.append(f"本工作块的 {len(group_rows)} 个方法与种子组合均未触发进展判据。")
    for tag,title in (("development","开发评测"),("regression","公开回归")):
        v=selection[tag]
        first="、".join(f"{reason}（{count} 案）" for reason,count in list(v["first_failures"].items())[:3])
        if first:
            lines.extend(["",f"{title}最常见的首个失败为 {first}。"])
    lines.extend(["",f"[逐案结果]({stem}-cases.csv) · [权重原路径、SHA-256 与逐场景变化]({stem}-summary.json)",""])
    write_text(destination/(stem+"-review.md"),"\n".join(lines))
    write(destination/(stem+"-summary.json"),review)
    return review




def materialize_review(root, number):
    destination = root/"B"/"reviews"/f"r{number:02d}"
    name = f"MM03-r{number}"
    files = [destination/(name+suffix) for suffix in ("-review.md","-cases.csv","-summary.json")]
    boundary = read(round_dir(root,number)/"review_pause.json")
    if boundary.get("state")!="paused" or boundary.get("after_round")!=number:
        raise ValueError("The requested review boundary is not recorded")
    with (root/"locks"/f"round_review_r{number}.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        details = read(files[-1])
        if not all(f.is_file() for f in files) or details.get("pause")!=boundary:
            details = inspect_work_block(root,number,destination)
    return details,files
