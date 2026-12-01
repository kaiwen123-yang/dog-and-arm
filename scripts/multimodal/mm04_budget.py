"""Durable, shared allocations for independent confirmations."""
import fcntl
from pathlib import Path
import re
from scripts.multimodal.mm03_launch import read,write,now

def reserve_confirmation(root,key,case_count,first_success=False):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+",key) or not isinstance(case_count,int) or case_count<1:
        raise ValueError((key,case_count))
    folder=Path(root)/"F/confirmation-reservations"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"ledger.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=folder/(key+".json")
        if path.exists():
            row=read(path)
            if (row["cases"],row["first_success"])!=(case_count,first_success):
                raise ValueError("Changed group reservation "+key)
            return row["granted"]
        rows=[read(p) for p in folder.glob("*.json")]
        paid=sum(r["cases"] for r in rows if r["granted"])
        ordinary=sum(r["cases"] for r in rows if r["granted"] and not r["first_success"])
        allowed=paid+case_count<=576 and (first_success or ordinary+case_count<=571)
        write(path,dict(key=key,cases=case_count,granted=allowed,first_success=first_success,time=now()))
        return allowed

