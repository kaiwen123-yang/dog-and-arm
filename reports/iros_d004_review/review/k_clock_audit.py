"""Read-only. Stream this script to D54's python -B -, save stdout on the workstation.

Checks ONLY the frozen D002 parent records and frozen D004 panel. It never
imports a controller, integrates physics, dispatches a job, or writes a file.
"""
from pathlib import Path
import json
import hashlib
import numpy as np

root = Path("/root/autodl-tmp")
v = root/"iros-track-20261212-01a26974"
src = root/"iros-d004-20261212"/"src"
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src/"panel.json")=="394d14a2b57fc0ea881c436e9c3cba5f0a8e1c08561517922e3f45d58e963eea"
assert sha(src/"factors.py")=="95372184efb28684a2efd3baaf0e8a568ea77ca3eaa634973823291c4f1eb37d"
assert sha(v/"verified.json")=="ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909"
master = read(v/"verified.json")
panel = read(src/"panel.json")["K"]
assert len(panel)==12 and len(set(row["root"]for row in panel))==4
assert len(set((r["root"],r["task"],r["load"])for r in panel))==12
assert all(sha(v/"src"/k)==h for k,h in master['sources'].items())
out=[]
for i,row in enumerate(panel):
    unit=master["panels"][row["origin"]]
    d=v/row["origin"]
    plan=read(d/"plan.json")
    k=row["key"]
    folder=d/k
    job=plan["jobs"][k]
    rec=read(folder/"result.json")
    assert sha(folder/"result.json")==unit["receipt_sha"][k]
    assert sha(d/"plan.json")==unit["plan"]==rec["plan"]==read(folder/"issued.json")["plan"]
    assert sha(folder/"trace.npz")==rec["trace"]==row["trace"]
    assert row["full"]==rec["full"] and row["early"]==rec["entry"]["early"]
    assert row["root"]==rec["root"] and row["task"]==rec["task"] and row["load"]==job["load"]
    assert job==rec["job"] and job["controller"]=="K" and job["module"]=="regular"
    assert job["pull"]==[3.35,5.9,2.35] and job["push"]==[3.65,8.4,5.5]
    assert plan["friction"]=={"lo":.1,"mid":1.6,"hi":3.2}
    assert plan["phase"]["dx"]==plan["phase"]["dy"]==0
    with np.load(folder/"trace.npz",allow_pickle=False) as z:
        x,s,e,f,u,iq = [z[g] for g in ("control","sensor","exposure","signals","applied","image_sha")]
        assert len(z["qpos"])==len(z["qvel"])==len(u)+1
    n=len(u)
    assert (n-1)*10<len(f)==rec["steps"]<=n*10 and n==rec["decisions"]==len(x)==len(s)
    assert np.array_equal(x[:,0],np.arange(n)) and np.array_equal(x[:,1],f[::10,0])
    assert np.array_equal(x[:,-9:].astype(u.dtype),u) and np.array_equal(s[1:,68:75],u[:-1,2:])
    assert np.array_equal(s[:,-2],(.02*np.arange(n)).astype(s.dtype))
    assert np.array_equal(e[:,0],np.arange(0,rec["entry"]["tick"]+1,5))
    assert len(iq)==len(e)==rec["frames"]
    ends=[event["end_step"]for event in rec["event_log"]]
    assert np.array_equal(np.searchsorted(ends,np.arange(len(f)),side="right"),f[:,0])
    op=np.flatnonzero(x[:,3]==4)
    b=int(op[0])
    assert b==rec["sw"]
    # We only use the actual start/end template cursors seen in the successful reference records.
    p6=np.flatnonzero(x[:,3]==6)
    j6=int(x[p6[0],2]) if len(p6)else None
    hand=s[b+6:b+11]
    assert len(hand)==5 and np.all((hand[:,22]>=.012)&(hand[:,22]<=.035)&(abs(hand[:,45])<.04))
    last=int(np.flatnonzero(x[:,3]<=5)[-1])
    assert np.all(np.diff(x[b:last+1,2])==1)
    out.append(dict(index=i,origin=row["origin"],key=k,task=row['task'],root=row["root"],trace=row["trace"],
                    pass_E12=rec["full"],first_permit_minus_E2_ms=20*rec["entry"]["tick"]-2*ends[1],
                    exposure_count=len(e),template_open_tick=b,template_begin4=int(x[b,2]),
                    template_begin6=j6,template_open_minus_E4_ms=b*20-2*ends[3],
                    A_jaw_ready_at_t10=True,episode_ends_at_relative_tick=n-1-b,
                    B_earliest_possible_ms_before_end=(len(f)-10*(b+50))*2,
                    E5_minus_template_open_ms=ends[4]*2-20*b if len(ends)>=5 else None))
for r in out:
    siblings=[q for q in out if q["task"]==r["task"]]
    assert len({q["template_begin4"]for q in siblings})==1
    end,={q["template_begin6"]for q in siblings if q["template_begin6"] is not None}
    start=end-31-125+1-r["template_begin4"]
    r["C_earliest_change_relative_tick"]=start
    r["K_ended_before_C"]=r["episode_ends_at_relative_tick"]<start
assert sum(r["pass_E12"] for r in out)==6
print(json.dumps(out,indent=2,allow_nan=False))
