"""Materialize and verify a scientific executable from tracked local blobs, without fetching historical outputs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from scripts.mm07.common import REPO,ROOT,now,write,digest

def build(component):
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    dest=ROOT/"versions"/head;dest.mkdir(exist_ok=True)
    roots=["scripts","learning","config","description","sim","assets","results/planning/multimodal_mm07_20261203/registration.json",
        "docs/MM07_PHYSICAL_DEVELOPMENT_CRITERIA_20261203.md"]
    listing=subprocess.check_output(["git","ls-tree","-rz",head,"--",*roots],cwd=REPO).split(b"\0")
    rows={}
    for row in listing:
        if not row:continue
        ident,r=row.split(b"\t",1);mode,kind,sha=ident.decode().split();rel=os.fsdecode(r)
        src=REPO/rel
        if not src.is_file():raise RuntimeError("Missing runtime file "+str(src))
        data=src.read_bytes()
        if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=sha:raise RuntimeError("Working source differs from committed blob: "+rel)
        out=dest/rel;out.parent.mkdir(exist_ok=True,parents=True)
        if out.exists():
            if out.read_bytes()!=data:raise RuntimeError("Existing runtime version differs: "+str(out))
        else:
            out.write_bytes(data);out.chmod(0o555 if mode=="100755" else 0o444)
        rows[rel]=sha
    for name in (".venv",".conda","vendor"):
        if not (dest/name).exists():(dest/name).symlink_to((REPO/name).resolve())
    marker=dest/"source.json"
    if not marker.exists():write(marker,dict(revision=head,tree=subprocess.check_output(["git","rev-parse","HEAD^{tree}"],text=True).strip(),blobs=rows,
        dependencies={k:importlib.metadata.version(k) for k in ("mujoco","numpy","torch","scipy")},at=now()))
    target=ROOT/"components"/(component+".json");new=dict(path=str(dest),revision=head,manifest_sha256=digest(marker))
    if target.exists() and json.loads(target.read_text())!=new:raise ValueError("Component already pinned: "+component)
    write(target,new);print(component,head)
if __name__=="__main__":
    import sys
    build(sys.argv[1])
