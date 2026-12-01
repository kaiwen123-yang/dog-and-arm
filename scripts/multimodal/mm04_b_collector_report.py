"""Compare already paid deterministic L-BC physics and collection times on D54."""
import argparse
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scripts.multimodal.mm03_launch import write,now


@lru_cache(maxsize=64)
def policy_hash(path):
    h=hashlib.sha256()
    with np.load(path) as f:
        for k in sorted(f.files):
            h.update(k.encode()+b"\0")
            h.update(np.ascontiguousarray(f[k]).view(np.uint8))
    return h.hexdigest()


def wall(path):
    born=subprocess.check_output(["stat","-c","%w",str(path.parent)],text=True).strip()
    return path.stat().st_mtime_ns/1e9-datetime.fromisoformat(born).timestamp()


def key(row):
    return tuple(row[k] for k in ("scene","side","goal","group","variant","split"))


def compare(root,limit,previous_persistent=False):
    pairs=[]
    for folder in sorted((root/"B/L-BC").glob("seed*/block*")):
        old=defaultdict(list)
        new=[]
        for p in sorted((folder/"episodes").glob("*/result.json")):
            row=json.loads(p.read_text())
            tag=row.get("collector")
            if tag==("persistent-v2" if previous_persistent else "persistent-v1"):
                new.append((p,row))
            elif (tag=="persistent-v1" if previous_persistent else tag is None and (p.parent/"transitions.npz").is_file()):
                old[key(row)].append((p,row))
        seen=set()
        for p,row in new:
            if len(pairs)>=limit: break
            case=key(row)
            if case in seen or not old[case]: continue
            for q,ref in old[case]:
                if policy_hash(row["policy"])==policy_hash(ref["policy"]): break
            else: continue
            seen.add(case)
            if previous_persistent:
                hashes=ref["decision_digests"]
            else:
                with np.load(q.parent/"transitions.npz") as f:
                    hashes={k:hashlib.sha256(np.ascontiguousarray(f[k]).view(np.uint8)).hexdigest()
                            for k in f.files if k!="home"}
            exact=hashes==row["decision_digests"]
            quantities=("active","prefix","physics_steps","failure","passed","stop_drift_m",
                        "stop_heading_rad","mean_tracking_mse")
            same_metrics=all(row[k]==ref[k] for k in quantities)
            pairs.append(dict(seed=folder.parent.name,case=list(case),old=str(q),new=str(p),
                same_policy_sha256=policy_hash(row["policy"]),full_decision_columns=list(hashes),
                exact_decision_tensors=exact,exact_physical_metrics=same_metrics,
                fused_wheel_steps=row.get("fused_wheel_steps"),mixed_contact_handoffs=row.get("mixed_contact_handoffs"),
                differing_columns=[k for k in hashes if hashes[k]!=row["decision_digests"].get(k)],
                physical_steps_each=row["physics_steps"],active=row["active"],prefix=row["prefix"],
                old_wall_s=ref["wall_s"] if previous_persistent else wall(q),
                new_wall_s=row["wall_s"] if previous_persistent else wall(p),model_cache_hit=row["cache_hit"],
                old_files_bytes=sum(x.stat().st_size for x in q.parent.iterdir() if x.is_file()),
                new_files_bytes=sum(x.stat().st_size for x in p.parent.iterdir() if x.is_file())))
    if not pairs: raise SystemExit("Awaiting matched paid L-BC cases")
    old=sum(r["old_wall_s"] for r in pairs)
    new=sum(r["new_wall_s"] for r in pairs)
    report=dict(measured_beijing=now(),pairs=pairs,paired=len(pairs),
                same_policy_physics=all(r["exact_decision_tensors"] and r["exact_physical_metrics"] for r in pairs),
                old_wall_s=old,new_wall_s=new,paired_case_wall_ratio=old/new,
                sum_physics_steps_per_side=sum(r["physical_steps_each"] for r in pairs),
                old_files_bytes=sum(r["old_files_bytes"] for r in pairs),
                new_files_bytes=sum(r["new_files_bytes"] for r in pairs),
                scope="Already settled training episodes; old and new share deterministic checkpoint and local condition. Timings include concurrent host load. No extra simulation or optimizer updates.")
    out=root/"B"/("collector-performance-v2.json" if previous_persistent else "collector-performance.json")
    write(out,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("pairs","scope")}))
    if not report["same_policy_physics"]: raise RuntimeError("Investigate matched trajectory discrepancy")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--limit",type=int,default=16)
    p.add_argument("--against-persistent",action="store_true")
    a=p.parse_args()
    compare(a.root,a.limit,a.against_persistent)
