"""Sanitized, restartable evidence for simulation, G2+ gates and verified release migrations."""
from scripts.mm08.io8 import *
from collections import Counter
import shutil
A=R/"advance"
V=R/"L5/E0-wide-v1"
S=R/"storage/release-v1"
def maybe(p):return read(p) if p.is_file() else {}
def checkpoint(dest):
    receipts=[read(p) for p in sorted((S/"done").glob("*.json"))]
    groups=read(S/"groups.json")
    assert all(x["name"]==groups[x["index"]]["name"] and x["verified"] and (x["sha256"]==x.get("readback_sha256") or x.get("github_digest")=="sha256:"+x["sha256"]) for x in receipts)
    summary=dict(at=now(),batches=len(receipts),total_batches=len(groups),members=sum(x["members"] for x in receipts),
                 removed=sum(x["removed"] for x in receipts),source_logical_bytes_removed=sum(x["logical_bytes_removed"] for x in receipts),
                 observed_free_space_delta_during_unlinks=sum(x["free_after"]-x["free_before"] for x in receipts),
                 note="Free space also changes with ongoing simulation output. Source byte counts exclude temporary transfer staging.",
                 receipts=receipts)
    write(dest/"storage/release-receipts.json",summary)
    for src,out in [(S/"groups.json","storage/release-groups.json"),(R/"storage/b0-restore-check.json","storage/b0-restore-check.json"),
        (R/"storage/B0-hot/b0-restore-map.json","storage/b0-restore-map.json"),(R/"audit/dart-reconciliation.json","audit/dart-reconciliation.json"),
        (R/"audit/pulse-calibration.json","audit/pulse-calibration.json"),(R/"audit/views-live.json","audit/views-live.json"),
        (R/"gates/G2.json","gates/G2.json"),(A/"pipeline.json","advance/pipeline.json"),(A/"eval-status.json","advance/eval-status.json")]:
        if src.is_file():write(dest/out,read(src))
    models=[]
    for src in sorted([*A.glob("models/*/*/u*.json"),*V.glob("u*.json")]):
        v=read(src);pt=src.with_suffix(".pt");h=v.get("sha256")
        if not h or sha(pt)!=h:raise ValueError(str(pt))
        target=dest/pt.relative_to(R)
        if not target.exists():
            with atomic(target) as f:
                with pt.open("rb") as z:shutil.copyfileobj(z,f)
        assert sha(target)==h
        write(target.with_suffix(".json"),v)
        models.append(dict(file=target.relative_to(dest).as_posix(),sha256=h,updates=v["updates"],bytes=target.stat().st_size))
    for src in [*A.glob("scores/*.json"),*A.glob("history/*.json"),*A.glob("release/*.json"),*A.glob("downstream/*/*/comparison.json"),
                *A.glob("data/lock-*.json"),*V.glob("dev-u*.json"),*A.glob("frozen-results.json")]:
        write(dest/src.relative_to(R),read(src))
    recent=dict(at=now(),formal=maybe(A/"train-status.json"),evaluation=maybe(A/"eval-status.json"),pipeline=maybe(A/"pipeline.json"),
        data=maybe(A/"data/progress.json"),verified_views=maybe(R/"audit/views-live.json"),vision=maybe(V/"worker.json"),models=models)
    write(dest/"advance/latest.json",recent)
    return summary,recent
def signature():
    return dict(formal_checkpoints=len(list(A.glob("models/*/*/u*.json"))),release_groups=len(list(S.glob("done/*.json")))//10,
        screens=len(list(A.glob("scores/*.json"))),vision=len(list(V.glob("dev-u*.json"))),pipeline=maybe(A/"pipeline.json").get("state"),
        sensory=maybe(R/"audit/views-live.json").get("valid",0)//500,finished_shipping=len(list(S.glob("done/*.json")))==len(read(S/"groups.json")))
