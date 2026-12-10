"""CPU/GPU admission and crash-safe, per-case decision accounting."""
import fcntl, shutil, subprocess
from scripts.mm08.io8 import *

G=2**30
CG=Path("/sys/fs/cgroup")
def ints(p):
    return {l.split()[0]:int(l.split()[1]) for l in p.read_text().splitlines() if len(l.split())==2}
def memory():
    s=ints(CG/"memory.stat")
    psi=(CG/"memory.pressure").read_text()
    return dict(current=int((CG/"memory.current").read_text()),limit=int((CG/"memory.max").read_text()),
        stat={k:s.get(k,0) for k in ("anon","file","inactive_file","file_dirty","file_writeback","slab","shmem","slab_reclaimable")},
        psi=psi,full10=float(psi.split("full avg10=")[1].split()[0]),events=ints(CG/"memory.events"))
def admit(m,extra):
    s=m["stat"]
    clean=max(0,min(s["file"]-s["shmem"],s["inactive_file"])-s["file_dirty"]-s["file_writeback"])
    # Credit a bounded fraction of clean inactive pages. Keep the 85% limit and PSI stop.
    credit=int(clean*(.70 if m["full10"]<.5 else .55)) if m["full10"]<2 else 0
    projected=m["current"]-credit+extra
    return projected<.85*m["limit"] and m["full10"]<2,projected,credit
def gpu():
    def query(mode,keys):
        return subprocess.check_output(["nvidia-smi","--query-"+mode+"="+keys,"--format=csv,noheader,nounits"],text=True).strip()
    free,used,util=map(int,query("gpu","memory.free,memory.used,utilization.gpu").splitlines()[0].split(","))
    return dict(free_MiB=free,used_MiB=used,utilization=util,processes=query("compute-apps","pid,used_gpu_memory").splitlines())
def proc(pid):
    try:
        p=Path(f"/proc/{pid}")
        s=(p/"stat").read_text().rsplit(")",1)[1].split()
        return dict(cpu_s=(int(s[11])+int(s[12]))/os.sysconf("SC_CLK_TCK"),pss_kib=int((p/"smaps_rollup").read_text().split("Pss:")[1].split()[0]),io=ints(p/"io"),wchan=(p/"wchan").read_text().strip())
    except (OSError,IndexError):return {}
@contextlib.contextmanager
def mutex(path,block=True):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if block else fcntl.LOCK_NB))
        yield f
CAP=REG["native_decisions"]["initial"]|dict(warp=REG["warp_dev_only_decision_cap"])
def modify(action):
    p=R/"ledger/budget.json"
    with mutex(p.with_suffix(".lock")):
        b=read(p) if p.exists() else dict(roles={k:dict(cap=v,paid=0,steps=0,uncertain=0) for k,v in CAP.items()},active={})
        res=action(b)
        for role,z in b["roles"].items():
            assert z["paid"]+z["uncertain"]+sum(x["bound"] for x in b["active"].values() if x["role"]==role)<=z["cap"]
        b["at"]=now();write(p,b)
        return res
def reserve(name,role,bound):
    def go(b):
        a=b["active"]
        if name in a:raise RuntimeError("duplicate reservation: "+name)
        z=b["roles"][role]
        available=z["cap"]-z["paid"]-z["uncertain"]-sum(x["bound"] for x in a.values() if x["role"]==role)
        if bound>available:raise OverflowError((role,available,bound))
        a[name]=identity()|dict(role=role,bound=bound)
    modify(go)
def settle(name,n,steps,status,unknown=0):
    def go(b):
        x=b["active"].pop(name)
        assert n>=0 and n+unknown<=x["bound"] and 0<=steps<=n*10
        z=b["roles"][x["role"]];z["paid"]+=n;z["steps"]+=steps;z["uncertain"]+=unknown
        append(R/"ledger/charges.jsonl",dict(name=name,at=now(),decisions=n,steps=steps,status=status,unresolved=unknown,reservation=x))
    modify(go)
def recover():
    def go(b):
        for k,x in list(b["active"].items()):
            if live(x):continue
            p=R/"cases"/k/"result.json"
            z=b["roles"][x["role"]]
            if p.is_file():
                v=read(p);z["paid"]+=v["paid"];z["steps"]+=v["substeps"]
                reason="atomic result recovered"
            else:
                z["uncertain"]+=x["bound"];reason="unresolved debit held apart until reconciliation"
            append(R/"ledger/recovery.jsonl",dict(name=k,reason=reason,at=now(),reservation=x))
            del b["active"][k]
    modify(go)
def regression():
    import numpy as np
    m=memory();test=dict(m,stat={k:0 for k in m["stat"]},full10=0)
    check=[admit(dict(test,current=int(r*m["limit"])),int(3.8*G))[0] for r in (.7,.87,.97,.7)]
    assert check==[True,False,False,True]
    hist=0;blocked=0
    for line in (O/"resources/timeseries.jsonl").open():
        v=json.loads(line)
        if "memory_current" in v and not (v["native_reserved"] or v["heavy_reserved"]):
            hist+=1;blocked+=v["memory_current"]+3.8*G>=.85*v["memory_limit"]
    write(R/"audit/admission.json",dict(at=now(),history_idle=hist,old_blocked=blocked,history_cache="unrecorded",synthetic=check,
          live=m,probe=admit(m,2*G),process=proc(os.getpid()),gpu=gpu(),free=shutil.disk_usage(R).free))
    print(hist,blocked,check,admit(m,2*G))
if __name__=="__main__":regression()

