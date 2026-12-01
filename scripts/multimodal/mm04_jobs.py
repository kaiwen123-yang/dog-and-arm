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
        yield make(f"B-warm-{seed}","mm04_b",["--seed",seed,"--method","warm"],low[seed].with_name("result.json"),train_refs,gpu=1,BC=8000)
        for variant in ("belief","window","oracle"):
            dest=f"C/{variant}/seed{seed}"
            yield make(f"C-{variant}-{seed}","mm04_c",["--seed",seed,"--variant",variant,"--index",members,"--encoder",encoder],
                       dest+"/result.json",[encoder,members,*[root/("C/labels/"+e.parent.name+".npz") for e in episodes]],
                       gpu=1,supervised_sequence=8000)
        for stage,variant in (("r59","r59"),("anchors","shared"),("model","shared")):
            group="D" if stage=="r59" else "E"
            more=[root/f"E/anchors/shared/seed{seed}/block0/actual.json"] if stage=="model" else []
            source=root/"inputs"/("de-"+stage+".ready")
            extra=[]
            if stage=="anchors":
                source=root/f"D/r59/r59/seed{seed}/block0/episodes/ep000011/result.json"
            if stage=="model":
                source=REPO/"scripts/multimodal/mm04_e.py"
                more.extend([belief[seed].with_name("result.json"),low[seed].with_name("result.json")])
                extra=["--belief",belief[seed],"--low",low[seed]]
            yield make(f"{group}-{stage}-{seed}","mm04_de",["--legacy",LEGACY,"--seed",seed,"--block",0,"--variant",variant,"--stage",stage,*extra],
                       f"{group}/{stage}/{variant}/seed{seed}/block0/actual.json",[plant,encoder,source,*more],
                       1, int(stage!="anchors"), **({"control_intervals":262144,"critic_warm":2048,"BC":512,"critic":8192,"actor":4096}
                          if stage=="r59" else {"anchors":384} if stage=="anchors" else {"WM":4000,"bridge":600}))
    yield make("A-compare","mm04_evidence",["compare"],"A/repeatability.json",
               [root/f"A/diagnostics/diag-{i:02d}.json" for i in range(18)])
    for i in range(18):
        yield make(f"A-diagnostic-{i:02d}","mm04_evidence",["diagnostic","--index",i],f"A/diagnostics/diag-{i:02d}.json",
                   [plant,root/"A/widths.json",*deps_for(DIAGNOSTICS[i//6])],1,1,evaluation_episodes=1)
    for seed in SEEDS:
        for i in range(40):
            folder=root/f"B/legacy/seed{seed}/{i:02d}"
            legacy=LEGACY/f"A/low/seed{seed}/block0/deploy.pt"
            yield make(f"B-legacy-{seed}-{i:02d}","mm04_b_native",
                       ["--index",i,"--split","dev","--legacy-policy",legacy,"--output",folder],
                       folder/"result.json",[plant,legacy],1,evaluation_episodes=1)
        for method in ("L-BC","L-PPO"):
            prior=low[seed].with_name("result.json")
            for block in range(1,5):
                folder=root/f"B/{method}/seed{seed}/block{block}"
                extra=[root/"inputs/b-common-ready.json"] if block<=2 else [root/f"F/extensions/B/{method}/seed{seed}/block{block}.json"]
                yield make(f"B-block-{method}-{seed}-{block}","mm04_b",["--seed",seed,"--method",method,"--block",block,"--workers",2],
                           folder/"result.json",[prior,*extra],2,1,control_intervals=1048576,BC=1024,
                           PPO=4096 if method=="L-PPO" else 0,evaluation_episodes=40)
                prior=folder/"result.json"
        for variant in ("M-BC","M-RL","M-RL-WM"):
            gates=[root/"E/admitted.json"] if variant=="M-RL-WM" else []
            parents=[belief[seed].with_name("development.json"),low[seed].with_name("result.json")]
            prev=[]
            for block in range(1,9):
                folder=root/f"D/main/{variant}/seed{seed}/block{block}"
                extension=[] if block==1 else [root/f"F/extensions/D/{variant}/seed{seed}/block{block}.json"]
                current=[root/f"D/r59/r59/seed{seed}/block0/episodes/ep000011/result.json"]
                if block>1:
                    from scripts.multimodal.mm04_de_common import common_parent
                    current.append(common_parent(root,seed,block)/"actual.json")
                if variant=="M-RL-WM":
                    current.append(root/f"E/active/block{block}.json")
                    if (folder/"wait_for_block_model.json").exists():
                        current.append(root/f"E/model/shared/seed{seed}/block{block}/actual.json")
                yield make(f"D-main-{variant}-{seed}-{block}","mm04_de",
                           ["--stage","main","--legacy",LEGACY,"--seed",seed,"--block",block,"--variant",variant,
                            "--belief",belief[seed],"--low",low[seed]],folder/"actual.json",
                           [*parents,*prev,*gates,*extension,*current,REPO/"scripts/multimodal/mm04_de_common.py"],3 if variant=="M-RL-WM" else 1,1,
                           control_intervals=524288,BC=2048,actor=8192 if variant!="M-BC" else 0,
                           critic=16384 if variant!="M-BC" else 0,evaluation_episodes=8+20*(block%2==0))
                prev=[folder/"actual.json"]
        for variant in ("no-WM","H8-current","CF32-current"):
            yield make(f"E-probe-{variant}-{seed}","mm04_de",
                       ["--stage","probe","--legacy",LEGACY,"--seed",seed,"--variant",variant,
                        "--belief",belief[seed],"--low",low[seed]],f"E/probe/{variant}/seed{seed}/block0/actual.json",
                       [root/f"E/model/shared/seed{seed}/block0/actual.json",REPO/"scripts/multimodal/mm04_e.py"],2 if variant=="CF32-current" else 1,1,
                       BC=512,evaluation_episodes=8,extra_physics_substeps=1310720 if variant=="CF32-current" else 0)
    from scripts.multimodal.mm04_bc_jobs import bc_jobs
    from scripts.multimodal.mm04_e_jobs import e_jobs
    yield from bc_jobs(root,make)
    yield from e_jobs(root,make)
    if (REPO/"scripts/multimodal/mm04_selection_jobs.py").exists():
        from scripts.multimodal.mm04_selection_jobs import selection_jobs
        yield from selection_jobs(root,make)
    if any((root/"success").glob("*.json")) or any((root/"A/B/success").glob("*.json")):
        yield make("F-first-success","mm04_final",["first-success"],"F/first-success.json",[],1,1,confirmation_episodes=5)
    yield make("F-formal","mm04_final",["formal","--workers",16],"F/formal.json",
               [root/"F/final-selection.json",root/"A/legacy-lock.json"],16,1,formal_episodes_max=648)

