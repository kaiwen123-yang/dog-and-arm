"""Registered MM05 dependency graph. A1 uses trained B finalists, C/E may arrive late."""
from scripts.multimodal.mm05_common import ROOT,SEEDS

def catalog():
    yield "F-raw-retention","mm05_retain",[],[],"F/retention-complete.json",0,0
    a0="A/A0-initial-parent.json";bank="D/bank/ready.json"
    a1="A/A1-main-low.json"
    b=lambda method,seed,block:f"B/{method}/{seed}/block{block}/result.json"
    methods=("L05-BC","L05-PPO")
    for block in (1,2):
        for i,seed in enumerate(SEEDS):
            for m in methods:
                # The second local block only consumes its own previous low and the frozen reference pool.
                deps=[a0] if block==1 else [b(m,seed,1)]
                yield f"B-{m}-{seed}-{block}","mm05_low",[seed,m,block],deps,b(m,seed,block),3,1 if m=="L05-PPO" and i==0 else 0
        dest=a1 if block==1 else "A/B2-handoff.json"
        yield f"A-handoff-{block}","mm05_handoff",[block],[b(m,s,block) for m in methods for s in SEEDS],dest,4,1
    # A1 still requires six complete 40-case suites. Only the uniquely determined physical matrix can run early.
    if not (ROOT/a1).exists():
        from scripts.multimodal.mm05_common import read
        passes={m:[read(p)["development"]["passed"] for p in (ROOT/"B"/m).glob("*/block1/result.json")] for m in methods}
        if any(len(passes[m])==3 and sum(passes[m])>sum(passes[o])+40*(3-len(passes[o])) for m,o in (methods,methods[::-1])):
            yield "A-guaranteed-family-matrix","mm05_handoff",["prefetch"],[a0],"A/early-matrix-result.json",4,0
    yield "F-gpu-starts","mm05_gpu_starts",[],[a0],"F/low-starts/ready.json",1,0
    yield "F-backend","mm05_warp",["compare"],[bank],"F/backend-comparison.json",3,1
    for i,seed in enumerate(SEEDS):
        yield f"C-{seed}","mm05_memory",[seed],[a0]+([f"C/{SEEDS[i-1]}/ready.json"] if i else []),f"C/{seed}/ready.json",0,1
    yield "D-starter","mm05_task",["starter"],[a0],"D/starter/complete.json",3,1
    yield "D-main","mm05_task",["main"],[a1,bank],"D/main/complete.json",9,1
    yield "E-contact","mm05_world",["fit"],[a0,bank],"E/model-ready.json",3,0
    yield "C-review","mm05_memory",["review"],[f"C/{s}/ready.json" for s in SEEDS],"C/admission.json",3,0
    yield "E-first-contact","mm05_touch",[],["E/model-ready.json"],"E/touch-complete.json",1,0
    yield "E-withdrawal","mm05_withdrawal",[],["E/touch-complete.json"],"E/withdrawal/ready.json",1,0
    yield "F-memory-prefix","mm05_warm_prefix",[],["C/admission.json","E/withdrawal/ready.json"],"F/performance/prefix-index/complete.json",0,0
    yield "E-pair","mm05_world",["pair"],["E/model-ready.json","E/touch-complete.json","D/CUR-block2.json"],"E/admission.json",3,1
    yield "C-handoff","mm05_memory_handoff",[],[a1,"C/admission.json"],"C/handoff.json",3,0
    for method,receipt in (("MEM","C/handoff.json"),("WM","E/admission.json")):
        yield "D-enhance-"+method,"mm05_task",[method],[receipt,"D/CUR-block2.json","D/BC-block2-members.json"],f"D/{method}/complete.json",3,1
    gates=("C/handoff.json","E/admission.json")
    from scripts.multimodal.mm05_common import read
    positive=[g for g in gates if (ROOT/g).is_file() and read(ROOT/g)["admitted"]]
    control_deps=["D/review/M05-CUR/natural-stop.json",*(positive[:1] or gates)]
    yield "D-control","mm05_task",["control"],control_deps,"D/control/complete.json",3,1
    yield "F-GPU","mm05_warp",["train"],["F/backend-comparison.json","F/low-starts/ready.json",a0],"F/GPU-train.json",0,1
    yield "F-GPU-native","mm05_gpu_local",["native"],[a1,"F/GPU-train.json"],"F/GPU-result.json",4,1
    for success in ("first","first-new-public"):
        yield "F-success-"+success,"mm05_delivery",["first",success],[f"F/success/{success}.json"],f"F/success/{success}-checks/published.json",1,0
    for key,dependency in (("A1","A/A1-main-low.json"),("CUR-block2","D/CUR-block2.json")):
        yield "publish-"+key,"mm05_delivery",["milestone",key],[dependency],f"F/published-{key}.json",0,0
    yield "F-final","mm05_delivery",["final"],["D/main/complete.json","D/MEM/complete.json","D/WM/complete.json","D/control/complete.json",
        "D/starter/complete.json","A/B2-handoff.json","F/GPU-result.json","F/retention-complete.json","E/withdrawal/ready.json"],"F/published-final.json",16,1


def jobs():
    from scripts.multimodal.mm05_telemetry import sample
    from scripts.multimodal.mm05_pace import update as delivery_pace
    import subprocess
    try:
        sample();delivery_pace()
    except (OSError,subprocess.SubprocessError) as error:
        # An unavailable resource counter cannot cancel a paid physics job.
        from scripts.multimodal.mm05_common import write
        write(ROOT/"F/resource-sample-error.json",dict(error=str(error)))
    import psutil
    from scripts.multimodal.mm05_common import read,write
    def live(job):
        p=ROOT/"F/leases"/(job[0]+".json")
        if not p.exists():return False
        r=read(p)
        if r.get("state")!="running":return False
        try:
            proc=psutil.Process(r["pid"])
            return proc.status()!=psutil.STATUS_ZOMBIE and abs(proc.create_time()-r["process_start"])<.01
        except psutil.NoSuchProcess:return False
    entries=list(catalog())
    import importlib
    from scripts.multimodal import mm05_allocation
    entries=importlib.reload(mm05_allocation).reservations(entries)
    def order(job):
        name=job[0]
        priority=0 if name.startswith(("F-success-","A-handoff-1","E-withdrawal","D-main")) else 1
        return (not live(job),priority)
    yield from sorted(entries,key=order)
