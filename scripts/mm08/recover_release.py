"""Retrieve one MM07 intermediate deploy from a verified Release shard, never overwrite existing data."""
from pathlib import Path,PurePosixPath
import io,json,hashlib,sys,urllib.request,zipfile,os,tempfile
def restore(directory,relative,out):
    if relative.startswith("/") or ".." in PurePosixPath(relative).parts or "\\" in relative:raise ValueError("unsafe path")
    groups=json.loads((directory/"release-groups.json").read_text(encoding="utf8"))
    receipts=json.loads((directory/"release-receipts.json").read_text(encoding="utf8"))["receipts"]
    group,x=next((g,v) for g in groups for v in g["files"] if v["path"]==relative)
    rec=next(v for v in receipts if v["name"]==group["name"] and v["verified"])
    assert rec["url"]=="https://github.com/kaiwen123-yang/dog-and-arm/releases/download/mm08-recovery-20261210/"+group["name"]
    with urllib.request.urlopen(urllib.request.Request(rec["url"],headers={"User-Agent":"MM08-restore"}),timeout=240) as stream:
        data=stream.read(rec["bytes"]+1)
    assert hashlib.sha256(data).hexdigest()==rec["sha256"]==rec["readback_sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert json.loads(z.read("manifest.json"))["files"]==group["files"]
        raw=z.read(relative)
    assert len(raw)==x["bytes"] and hashlib.sha256(raw).hexdigest()==x["sha256"]
    out=Path(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return x
if __name__=="__main__":
    folder=Path(__file__).resolve().parents[2]/"results/multimodal/mm08_20261210/storage"
    print(restore(folder,sys.argv[1],sys.argv[2]))
