"""MM08 D54 run identity. All runtime writes are confined to the new run."""
import contextlib, hashlib, json, os, tempfile, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO=Path(__file__).resolve().parents[2]
PLAN=REPO/"results/planning/mm08_20261210"
def read(p): return json.loads(Path(p).read_text(encoding="utf8"))
REG=read(PLAN/"registration.json")
R=Path(REG["runtime"]["root"])
O=R.parent/"mm07-20261203"
TASKS=REG["tasks"]
def now():return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
def sha(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
@contextlib.contextmanager
def atomic(p):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,prefix=".pending-") as f:
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name,p)
            d=os.open(p.parent,os.O_RDONLY)
            try:os.fsync(d)
            finally:os.close(d)
        finally:
            Path(f.name).unlink(missing_ok=True)
def write(p,x):
    with atomic(p) as f:
        f.write((json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist())+"\n").encode())
def seal(p,x):
    if p.exists():
        if key(read(p))!=key(x):raise ValueError(f"immutable identity changed {p}")
    else:write(p,x)
def append(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,"ab",buffering=0) as f:
        f.write((json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist())+"\n").encode())
        os.fsync(f.fileno())
def start(pid):
    try:
        v=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return None if v[0]=="Z" else int(v[19])
    except (FileNotFoundError,ProcessLookupError):return None
def live(x):return x.get("born") is not None and start(x["pid"])==x["born"]
def identity():return dict(pid=os.getpid(),born=start(os.getpid()),at=now())

