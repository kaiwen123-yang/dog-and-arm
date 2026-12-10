"""Deterministic first tranche. Only training and development sources are visible here."""
from scripts.mm08.io8 import *
from collections import defaultdict
import numpy as np

def stall():
    rows=defaultdict(list)
    for line in (R/"audit/stall/cases.jsonl").open():
        a=json.loads(line)
        if a["panel"]!="dev128" or a["status"]!="complete" or a["ever_approach_arm_in_reach"]:continue
        k=a["side"]+str(a["goal"])
        rows[k].append(a)
    selected=[]
    for t in TASKS:
        a=sorted(rows[t],key=lambda v:(v["draw_index"],v["updates"],v["id"]))
        pool={}
        for x in a:
            if x["draw_index"] not in pool:pool[x["draw_index"]]=x
            elif int(key(x["id"])[:8],16)<int(key(pool[x["draw_index"]]["id"])[:8],16):pool[x["draw_index"]]=x
        a=sorted(pool.values(),key=lambda v:v["last_window_median_distance_mm"])
        assert len(a)>=24
        for z in range(12):
            for pos in (min(len(a)//2-6,len(a)-24)+z,len(a)-1-z):
                v=a[pos];path=O/"runs"/v["id"]
                ph=np.load(path/"episode/shadow_phase.npy")
                i=int(np.flatnonzero(ph==2)[0])+300
                assert i<len(ph) and ph[i]==2
                selected.append(dict(task=t,source=v["id"],fork_tick=i,base=[v["family"],v["seed"],v["updates"]],draw_index=v["draw_index"]))
    selected=[selected[j*24+i] for i in range(24) for j in range(4)]
    assert len(set(x["draw_index"] for x in selected))==96
    seal(R/"splits/stall96.json",selected)
    return selected
def prepare():
    a=stall()
    specs=[]
    def job(name,role,mode,i,**kwargs):
        specs.append(dict(name=name,role=role,mode=mode,i=i,**kwargs))
    job("legacy-overload","L1","legacy-dart",42,stage=3,trace=True,video=True)
    job("clean-overload","L1","P6",42,stage=3,trace=True,video=True)
    job("slow-overload","L1","slow",42,stage=3,trace=True,video=True)
    for i in range(4):
        job(f"old-{i}","L2","P6",i,split="diagnostic",video=True)
        job(f"lead3-{i}","L2","v2",i,split="diagnostic",lead=.003,video=True,trace=True)
        job(f"hybrid-{i}","L2","hybrid",i,split="diagnostic",lead=.003,video=True,trace=True)
        job(f"a-early-{i}","L3","early",i,base=["A",1702,65536],split="diagnostic",video=True)
    for i in range(32):
        for v in ["E0","E1","E2","E3"]:
            job(f"nav-{v}-{i:03}","L5_closed","vision",i,variant=v,split="dev",end=2,trace=True)
    for i in range(4):
        for s in (3,4,6,9,10,5,7,8,11,1,2):
            job(f"suffix-{i}-{s:02}","L4_L5_shared","P6",i,stage=s,trace=True,video=True)
    for i in range(4):
        for name,v in [("measured",0.),("lead1",.001),("lead5",.005)]:
            job(f"{name}-{i}","L2","v2",i,split="diagnostic",lead=v,trace=True)
    for i in range(16):
        for mode in ("teacher_grip","student_grip","student","teacher"):
            if mode=="teacher" and i<4:continue
            job(f"claw-{i}-{mode}","L1","P6" if mode=="teacher" else "claw",i,stage=3,variant=mode,trace=True,video=i<4)
    for i,v in enumerate(a[:48]):
        for kind in ("original","phase","history","both","teacher","hold"):
            job(f"fork-{i:02}-{kind}","L1","fork",i,variant=kind,**v)
    for i in range(256):
        job(f"qual-{i:03}","L2","v2",i,split="teacher_qualification",lead=.003,trace=i<4)
    for i in range(64):
        for s in (2,3,4,6,9,10,5,7,8,11,1):
            if i>=4:job(f"suffix-{i}-{s:02}","L4_L5_shared","P6",i,stage=s,trace=s in (3,4))
        job(f"err-{i}","L3","dagger",i,stage=2,collect=True,video=i<4)
    for i in range(248):
        job(f"dart-{i:03}","L4_L5_shared","dart",i,stage=2,collect=True)
    for i in range(512,5512):
        job(f"view-{i:04}","L4_L5_shared","capture",i,split="train",collect=True,end=3)
    assert len({x["name"] for x in specs})==len(specs)
    seal(R/"plans/initial.json",specs)
    print(len(specs),key(specs))
if __name__=="__main__":prepare()

