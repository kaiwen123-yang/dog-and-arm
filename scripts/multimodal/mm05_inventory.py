"""Hash the D54 experiment's recoverable outputs, hashing hard-linked content only once."""
import gzip
import hashlib
import os
from collections import Counter
from pathlib import Path
from scripts.multimodal.mm05_common import ROOT,digest,write


def build():
    import json
    target=ROOT/"F/assets-inventory.jsonl.gz"
    temp=target.with_suffix(".part")
    seen={};counts=Counter();unique_bytes=0
    skip={str(ROOT/p) for p in ("F/warp-env","F/warp-cache","B/collector-cache","logs")}
    with gzip.open(temp,"wt",encoding="utf-8",compresslevel=3) as out:
        for base,dirs,files in os.walk(ROOT,followlinks=False):
            dirs[:]=sorted(x for x in dirs if str(Path(base)/x) not in skip and x!="__pycache__" and not (Path(base)/x).is_symlink())
            for name in sorted(files):
                p=Path(base)/name
                if p==target or p==temp or p==ROOT/"F/assets-inventory.json" or p.is_symlink() or name.endswith((".lock",".part",".tmp")):continue
                if p.parent==ROOT/"F" and name in ("status.json","throughput.json","throughput.jsonl","resources.jsonl","retention-live.json"):continue
                st=p.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
                if key not in seen:seen[key]=digest(p);unique_bytes+=st.st_size
                group=p.relative_to(ROOT).parts[0];counts[group]+=1
                out.write(json.dumps(dict(path=str(p.relative_to(ROOT)),bytes=st.st_size,sha256=seen[key]),separators=(",",":"))+"\n")
    temp.replace(target)
    summary=dict(root=str(ROOT),inventory=str(target),sha256=digest(target),files=sum(counts.values()),by_package=dict(counts),unique_bytes=unique_bytes,
        scope="experiment outputs, including retained PPO data, physical trajectories, snapshots, replay shards, optimizer and policy packages; dependency environments, transient telemetry and logs excluded")
    write(ROOT/"F/assets-inventory.json",summary)
    return summary
