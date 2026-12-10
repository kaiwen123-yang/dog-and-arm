"""Read-only index of old assets and distinct native, train-only recovery entries."""
from collections import Counter,defaultdict
import re,sys,os
from scripts.mm08.io8 import *

def assets():
    manifest=O/"F/assets.json"
    registered=R/"private/registered.json"
    assert sha(registered)==REG["evidence"]["F/assets.json"]
    assert sorted(read(manifest)["files"],key=key)==sorted(read(registered)["files"],key=key)
    items=read(manifest)["files"]
    pin={q["sha256"] for q in read(PLAN/"storage_index.json")["minimum_protected"]}
    bysha={a["sha256"]:a for a in items}
    assert len(items)==len(bysha)==5302 and len(pin)==122
    refs=defaultdict(set)
    paths={a["path"].encode():a["sha256"] for a in items}
    patt=re.compile(rb'/root/autodl-tmp/mm07-20261203/L[23]/(?:[ABC]/170[1-3]|E[0-3])/deploy-u\d{7}\.pt|[a-f0-9]{64}')
    def inspect(blob,tag):
        for token in patt.findall(blob):
            h=paths.get(token) or token.decode()
            if h in bysha:refs[h].add(tag)
    for p in Path("/proc").glob("[0-9]*/fd/*"):
        try:inspect(os.readlink(p).encode(),"open_fd")
        except OSError:pass
    for name in ["gates","runs","L2","L3","F","suites","data/cohorts","resources/jobs","ledger","logs","components","versions"]:
        for p in (O/name).rglob("*"):
            if p.is_symlink() or not p.is_file() or p.name=="assets.json":continue
            if p.suffix not in {".json",".jsonl",".log",".yaml",".txt",".sh",".py"}:continue
            if p.name.startswith("deploy-u") and p.suffix==".json":continue
            with p.open("rb") as f:
                tail=b""
                for b in iter(lambda:f.read(1<<20),b""):
                    inspect(tail+b,name)
                    tail=b[-180:]
    for p in O.rglob("*"):
        if p.is_symlink():inspect(str(p.resolve()).encode(),"symbolic")
    out=[];tot=Counter()
    for n,a in enumerate(items):
        p=Path(a["path"]);h=a["sha256"]
        reason="registered" if h in pin else "history" if refs[h] else "no_external_reference_found"
        before=p.stat() if p.is_file() else None
        ok=bool(before and before.st_size==a["bytes"] and sha(p)==h and all(getattr(p.stat(),k)==getattr(before,k) for k in ("st_ino","st_dev","st_mtime_ns","st_ctime_ns","st_size","st_nlink")))
        if not ok:reason="mismatch_or_missing"
        out.append(dict(relative=str(p.relative_to(R.parent)),bytes=a["bytes"],sha256=h,verified=ok,
            status=reason,reference_groups=sorted(refs[h]),retained=True))
        tot[reason]+=1
        if n%100==0:write(R/"storage/hash-progress.json",dict(checked=n+1,at=now(),counts=tot))
    write(R/"storage/server-assets.json",dict(at=now(),counts=tot,checked=len(out),logical_bytes=sum(x["bytes"] for x in out),
          matched=sum(x["verified"] for x in out),files=out,deleted=0,actual_freed_bytes=0))
    print(tot,flush=True)
def pool():
    import numpy as np
    from scripts.mm07.snapshots import read_state
    seen=set();matrix={t:{str(i):[] for i in range(1,12)} for t in TASKS}
    rejected=Counter()
    for p in sorted((O/"runs/L1").glob("b*/[0-9]*/result.json")):
        row=read(p)
        if not (row["split"]=="train" and row["success"] and row["controller"]=="teacher" and row["origin"]=="frame0"):continue
        ep=p.parent/"episode"
        task=row["side"]+str(row["goal"])
        q=np.load(ep/"qpos.npy",mmap_mode="r")
        v=np.load(ep/"qvel.npy",mmap_mode="r")
        for stage in range(1,12):
            meta=p.parent/f"stage-{stage:02d}.pkl.json"
            if not meta.is_file():rejected["absent"]+=1;continue
            m=read(meta);sfile=Path(m["path"]);i=m["tick"]
            assert m["split"]=="train" and m["phase"]==stage and m["origin"]==row["id"]
            assert sfile.parent==p.parent and sfile.name==f"stage-{stage:02}.pkl.zst"
            h=hashlib.sha256(q[i].tobytes()+v[i].tobytes()).hexdigest()
            if h in seen:rejected["duplicate"]+=1;continue
            seen.add(h)
            matrix[task][str(stage)].append(dict(source=row["id"],stage=stage,tick=i,physical=h,sha=m["sha256"],
                                                 draw=row["draw"]["id"],size=sfile.stat().st_size))
    counts={t:[len(m[str(i)]) for i in range(1,12)] for t,m in matrix.items()}
    write(R/"audit/pool-index.json",dict(pool=matrix,counts=counts,rejected=rejected,at=now(),validation="source+metadata+physical boundary; payload checked separately"))
    print(counts,flush=True)
    verified={t:[0]*11 for t in TASKS};bad=[]
    for i in range(max(map(max,counts.values()))):
        for task in TASKS:
            for j in range(1,12):
                cell=matrix[task][str(j)]
                if i>=len(cell):continue
                a=cell[i];p=O/"runs"/a["source"]/f"stage-{j:02}.pkl.zst"
                try:
                    assert sha(p)==a["sha"]
                    s=read_state(p)["native"]
                    assert len(s["judge"]["events"])==j==s["judge"]["i"] and s["world"]["tick"]==a["tick"]
                    assert s["draw"]["split"]=="train" and s["draw"]["id"]==a["draw"]
                    assert hashlib.sha256(s["arrays"]["qpos"][-1].tobytes()+s["arrays"]["qvel"][-1].tobytes()).hexdigest()==a["physical"]
                    verified[task][j-1]+=1
                    del s
                except Exception as e:bad.append([task,j,i,repr(e)])
        write(R/"audit/pool-readback.json",dict(at=now(),verified=verified,bad=bad,completed_rows=i+1))
        print(i+1,len(bad),flush=True)
        if len(bad)>=44:raise ValueError(bad[:2])
if __name__=="__main__":{"assets":assets,"pool":pool}[sys.argv[1]]()

