"""Hash the D54 experiment's recoverable outputs, hashing hard-linked content only once."""
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
from scripts.multimodal.mm05_common import ROOT,digest,write


def file_key(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns


def hash_stable(path,key):
    with path.open("rb") as stream:
        if file_key(os.fstat(stream.fileno()))!=key:raise RuntimeError(f"Asset changed before hash: {path}")
        value=hashlib.file_digest(stream,"sha256").hexdigest()
        if file_key(os.fstat(stream.fileno()))!=key:raise RuntimeError(f"Asset changed during hash: {path}")
    return value


def manifest_rows(files,root,stats):
    seen={};pending=deque()
    def pop():
        path,key=pending.popleft()
        result=seen[key]
        if not isinstance(result,str):
            result=result.result();seen[key]=result
        return dict(path=str(path.relative_to(root)),bytes=key[2],sha256=result)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in files:
            key=file_key(path.stat())
            if key not in seen:
                seen[key]=pool.submit(hash_stable,path,key)
                stats["unique_bytes"]+=key[2]
            pending.append((path,key))
            if len(pending)>=48:yield pop()
        while pending:yield pop()


def build():
    target=ROOT/"F/assets-inventory.jsonl.gz"
    temp=target.with_suffix(".part")
    counts=Counter();stats={"unique_bytes":0}
    skip={str(ROOT/p) for p in ("F/warp-env","F/warp-cache","B/collector-cache","logs")}
    def files():
        for base,dirs,names in os.walk(ROOT,followlinks=False):
            dirs[:]=sorted(x for x in dirs if str(Path(base)/x) not in skip and x!="__pycache__" and not (Path(base)/x).is_symlink())
            for name in sorted(names):
                p=Path(base)/name
                if p in (target,temp,ROOT/"F/assets-inventory.json") or p.is_symlink() or name.endswith((".lock",".part",".tmp")):continue
                if p.parent==ROOT/"F" and name in ("status.json","throughput.json","throughput.jsonl","resources.jsonl","retention-live.json","native-cpu-usage.json","delivery-pace.json","resource-sample-error.json"):continue
                if p.is_file():yield p
    with gzip.open(temp,"wt",encoding="utf-8",compresslevel=3) as out:
        for row in manifest_rows(files(),ROOT,stats):
            counts[Path(row["path"]).parts[0]]+=1
            out.write(json.dumps(row,separators=(",",":"))+"\n")
    temp.replace(target)
    summary=dict(root=str(ROOT),inventory=str(target),sha256=digest(target),files=sum(counts.values()),by_package=dict(counts),**stats,
        scope="experiment outputs, including retained PPO data, physical trajectories, snapshots, replay shards, optimizer and policy packages; dependency environments, transient telemetry and logs excluded")
    write(ROOT/"F/assets-inventory.json",summary)
    return summary
