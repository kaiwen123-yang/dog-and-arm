"""Index closed D54 assets. Hash bytes once; identities and restore commands remain inspectable after handoff."""
import hashlib
import os
from pathlib import Path
import sqlite3
import time
from scripts.mm07.common import ROOT,OLD,FROZEN,now,read,write,digest
def serve():
    index=ROOT/"F/asset-index.sqlite";conn=sqlite3.connect(index)
    conn.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,bytes INTEGER,mtime INTEGER,sha TEXT)")
    def row(p):
        st=p.stat();prior=conn.execute("SELECT bytes,mtime,sha FROM files WHERE path=?",(str(p),)).fetchone()
        if prior and prior[:2]==(st.st_size,st.st_mtime_ns):sha=prior[2]
        else:
            sha=digest(p);after=p.stat()
            if (after.st_size,after.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):return None
            conn.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)",(str(p),st.st_size,st.st_mtime_ns,sha))
        return dict(path=str(p),bytes=st.st_size,sha256=sha)
    while True:
        files=[ROOT/"data/base.json",ROOT/"splits/lock.json",*(Path(p["policy"]) for p in FROZEN["packages"])]
        files+=list((ROOT/"B/native-models").glob("*.mjb"))
        for pat in ("L2/*/*/deploy-*.pt","L2/*/*/durable.json","L3/E?/deploy-*.pt","L3/E?/durable.json","videos/*.mp4","components/*.json"):
            files.extend(p for p in ROOT.glob(pat) if ".partial." not in p.name)
        files.extend(Path(read(f)["path"]) for f in list(ROOT.glob("L2/*/*/durable.json"))+list(ROOT.glob("L3/E?/durable.json")))
        small=[r for p in files if p.exists() and (r:=row(p))]
        conn.commit()
        write(ROOT/"F/assets.json",dict(at=now(),files=small,raw_index=str(index),raw_index_query="sqlite3 "+str(index)+" 'select path,bytes,sha from files'",
            training_pool=str(ROOT/"data/base.json"),episodes=str(ROOT/"runs"),restore="ssh d54 'cd /root/autodl-tmp/dog-and-arm-mm07 && bash scripts/mm07/session.sh resume'",
            coverage="Frozen packages and full durable checkpoints itemized here; per-array byte hashes added only from completed episodes and sealed training shards."))
        for base,pattern in [(ROOT/"data/shards","*/ready.json"),(ROOT/"runs","**/episode/metadata.json")]:
            for receipt in base.glob(pattern):
                for p in receipt.parent.glob("*.npy"):row(p)
                conn.commit()
        if (ROOT/"F/complete.json").exists():return
        time.sleep(90)
if __name__=="__main__":serve()
