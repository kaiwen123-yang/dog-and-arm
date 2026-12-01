"""Registered, independently resumable units. All artifacts are on the D54 data volume."""
from dataclasses import dataclass
import json
from pathlib import Path
from scripts.multimodal.mm04_evidence import CASES,DIAGNOSTICS,LEGACY,checkpoint,directory

PY="/root/autodl-tmp/.mm04-py312/bin/python"
SEEDS=(1701,1702,1703)
REPO=Path(__file__).resolve().parents[2]

@dataclass
class Job:
    name: str
    argv: list
    product: Path
    needs: list
    native: int
    gpu: int
    reserve: dict

def jobs(root):
    plant=root/"inputs/plant.ready"
    def make(name,module,args,product,needs=(),native=0,gpu=0,**reserve):
        command=[PY,"-u","-m","scripts.multimodal."+module,*map(str,args),"--root",str(root)]
        return Job(name,command,root/product,[REPO/"scripts/multimodal"/(module+".py"),*needs],native,gpu,reserve)
    members=root/"inputs/c-members.json"
    episodes=[Path(x) for x in json.loads(members.read_text())] if members.exists() else []
    encoder=checkpoint(CASES[0])
    # A case release and a model file can arrive at different times during an archive restore.
    ref = root/"B/reference"
    def deps_for(case):
        return [directory(case)/"episode/metadata.json", directory(case)/"result.json",checkpoint(case)]
    yield make("A-lock","mm04_evidence",["lock"],"A/legacy-lock.json",[root/"inputs/legacy.ready"])
    for i,case in enumerate(CASES):
        yield make(f"A-video-{i}","mm04_evidence",["video","--index",i],
                   "A/videos/"+directory(case).name+".json",[plant,*deps_for(case)],1)
    yield make("A-widths","mm04_evidence",["widths"],"A/widths.json",
               [x for c in DIAGNOSTICS for x in deps_for(c)],gpu=1)
    for ep in episodes:
        yield make("C-label-"+ep.parent.name,"mm04_c_targets",["--episode",ep],
                   "C/labels/"+ep.parent.name+".npz",[plant,ep/"metadata.json"],1)
    for i in range(40):
        for split in ("train","dev"):
            yield make(f"B-ref-{split}-{i:02d}","mm04_b_native",["--index",i,"--split",split],
                       ref/split/f"{i:02d}"/"result.json",[plant],1,reference_episodes=1)
    train_refs=[ref/"train"/f"{i:02d}"/"result.json" for i in range(40)]
    low={}
    belief={}
    for seed in SEEDS:
        low[seed]=root/f"B/warm/seed{seed}/full.pt"
        belief[seed]=root/f"C/belief/seed{seed}/full.pt"
        yield make(f"B-warm-{seed}","mm04_b",["--seed",seed,"--method","warm"],low[seed],train_refs,gpu=1,BC=8000)
        for variant in ("belief","window","oracle"):
            dest=f"C/{variant}/seed{seed}"
            yield make(f"C-{variant}-{seed}","mm04_c",["--seed",seed,"--variant",variant,"--index",members,"--encoder",encoder],
                       dest+"/result.json",[encoder,members,*[root/("C/labels/"+e.parent.name+".npz") for e in episodes]],
                       gpu=1,supervised_sequence=8000)
        for stage,variant in (("r59","r59"),("anchors","shared"),("model","shared")):
            group="D" if stage=="r59" else "E"
            more=[root/f"E/anchors/shared/seed{seed}/block0/actual.json"] if stage=="model" else []
            source=root/"inputs"/("de-"+stage+".ready")
            yield make(f"{group}-{stage}-{seed}","mm04_de",["--legacy",LEGACY,"--seed",seed,"--block",0,"--variant",variant,"--stage",stage],
                       f"{group}/{stage}/{variant}/seed{seed}/block0/actual.json",[plant,encoder,source,*more],
                       1, int(stage!="anchors"), **({"control_intervals":262144,"critic_warm":2048,"BC":512,"critic":8192,"actor":4096}
                          if stage=="r59" else {"anchors":384} if stage=="anchors" else {"WM":4000,"bridge":600}))
    for i in range(18):
        yield make(f"A-diagnostic-{i:02d}","mm04_evidence",["diagnostic","--index",i],f"A/diagnostics/diag-{i:02d}.json",
                   [plant,root/"A/widths.json",*deps_for(DIAGNOSTICS[i//6])],1,1,evaluation_episodes=1)

