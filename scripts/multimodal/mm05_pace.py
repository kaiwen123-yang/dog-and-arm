"""Read-only delivery pace from durable samples and conditional budgets. Never controls a training stop."""
from datetime import datetime
import json
from pathlib import Path
import time
from scripts.multimodal.mm05_common import ROOT,read,write

DELIVERY=datetime.fromisoformat("2026-12-03T12:00:00+08:00")
FINAL_ALLOWANCE=4*3600


def recent_lines(path,byte_limit=512*1024):
    with path.open("rb") as f:
        f.seek(0,2);start=max(0,f.tell()-byte_limit);f.seek(start)
        if start:f.readline()
        return [json.loads(line) for line in f if line.strip() and line.endswith(b"\n")]


def gate(name):
    p=ROOT/name
    return read(p)["admitted"] if p.exists() else None


def update():
    output=ROOT/"F/delivery-pace.json"
    if output.exists() and time.time()-output.stat().st_mtime<120:
        previous=read(output)
        if previous.get("delivery_requested")==DELIVERY.isoformat() and previous.get("planning_final_hours")==FINAL_ALLOWANCE/3600:return
    source=ROOT/"F/throughput.jsonl"
    if not source.exists():return
    samples=recent_lines(source)
    if len(samples)<2:return
    last=samples[-1];first=min(samples,key=lambda x:abs(x["sample_epoch"]-(last["sample_epoch"]-600)))
    elapsed=max(1,last["sample_epoch"]-first["sample_epoch"])
    def high(row):
        return sum(v["students"] for k,v in row["curves"].items() if k.startswith(("D/main/","D/MEM/","D/WM/")))
    mem,wm=gate("C/handoff.json"),gate("E/admission.json")
    unit=524288*3
    minima=maxima=0
    for m in ("M05-BC","M05-RL","M05-CUR"):
        p=ROOT/f"D/review/{m}/natural-stop.json"
        lo,hi=(read(p)["last_block"],)*2 if p.exists() else (2,4)
        if m=="M05-CUR":
            if mem or wm:lo=hi=4
            elif mem is None or wm is None:hi=4
        minima+=lo*unit;maxima+=hi*unit
    for admitted in (mem,wm):
        if admitted:minima+=2*unit
        if admitted is not False:maxima+=2*unit
    actual=high(last);seconds=DELIVERY.timestamp()-last["sample_epoch"]
    available=seconds-FINAL_ALLOWANCE
    write(output,dict(sample_epoch=last["sample_epoch"],delivery_requested=DELIVERY.isoformat(),
        remaining_wall_hours=seconds/3600,planning_final_hours=FINAL_ALLOWANCE/3600,
        committed_high_students=actual,remaining_high_required=max(0,minima-actual),remaining_high_upper=max(0,maxima-actual),
        recent_high_decisions_per_s=(actual-high(first))/elapsed,recent_window_s=elapsed,
        high_decisions_per_s_required_at_upper=max(0,maxima-actual)/available if available>0 else None,
        MEM_admitted=mem,WM_admitted=wm,training_stop_control=False))
