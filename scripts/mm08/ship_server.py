"""MM07 release transport. Only sealed unpinned deploy weights can be retired."""
from scripts.mm08.io8 import *
from scripts.mm08.runtime import mutex
from scripts.analysis.mm08_storage import local,local_digest,remove_verified
import sqlite3,zipfile,re,pickletools,io,sys,shutil,collections
S=R/"storage/release-v1"
TAG="mm08-recovery-20261210"
pattern=re.compile(r"L(?:2/[ABC]/170[1-3]|3/E[0-3])/deploy-u[0-9]{7}\.pt")
def inventory():
    rows=read(R/"storage/server-assets.json")["files"]
    protected=read(PLAN/"storage_index.json")["minimum_protected"]
    pinned={a["sha256"] for a in protected}
    assert len(pinned)==122 and len(rows)==5302
    source=R/"private/registered.json"
    assert sha(source)==REG["evidence"]["F/assets.json"]
    official={a["path"]:a for a in read(source)["files"]}
    assert len(official)==5302
    groups=collections.defaultdict(list)
    for x in rows:
        if x["sha256"] in pinned:continue
        assert x["status"]=="no_external_reference_found" and x["verified"] and not x["reference_groups"]
        rel=x["relative"].removeprefix(O.name+"/")
        assert pattern.fullmatch(rel)
        a=official[str(O/rel)]
        assert a["sha256"]==x["sha256"] and a["bytes"]==x["bytes"]
        groups[rel.rsplit("/",1)[0]].append(dict(path=rel,sha256=a["sha256"],bytes=a["bytes"]))
    packs=[]
    for g,files in sorted(groups.items()):
        parts=[];total=0
        for x in sorted(files,key=lambda y:y["path"]):
            bound=(5 if not packs else 94)*2**20
            if parts and total+x["bytes"]>bound:
                packs.append(parts);parts=[];total=0
            parts.append(x);total+=x["bytes"]
        if parts:packs.append(parts)
    assert sum(map(len,packs))==5180 and len(packs)<950
    return [dict(name="mm07-"+p[0]["path"].rsplit("/",1)[0].replace("/","-")+"-"+Path(p[0]["path"]).stem[7:]+"-"+Path(p[-1]["path"]).stem[7:]+".zip",files=p) for p in packs]
def db():
    return sqlite3.connect((O/"F/asset-index.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
def location(rel):
    # B is an experiment family within L2, whereas O/B contains the protected native plant.
    if re.fullmatch(r"L2/B/170[1-3]/deploy-u[0-9]{7}\.pt",rel):
        for sub in ("L2","L2/B",str(Path(rel).parent)):
            parent=O/sub
            if parent.is_symlink() or parent.resolve()!=parent or os.path.ismount(parent) or parent.stat().st_dev!=O.stat().st_dev:
                raise ValueError("unsafe B parent")
        return (O/Path(rel).parent,Path(Path(rel).name))
    return O,Path(rel)
def claim(x,conn):
    rel=x["path"];assert pattern.fullmatch(rel)
    p,ident=local(*location(rel))
    assert p.stat().st_size==x["bytes"]
    a=read(p.with_suffix(".json"))
    assert a["path"]==str(p) and a["sha256"]==x["sha256"] and a["updates"]==int(p.stem.split("-u")[1])
    t=conn.execute("select bytes,mtime,sha from files where path=?",(str(p),)).fetchone()
    assert t==(x["bytes"],p.stat().st_mtime_ns,x["sha256"]),rel
    return p,ident
def verify_model(b,x):
    if hashlib.sha256(b).hexdigest()!=x["sha256"] or len(b)!=x["bytes"]:raise ValueError("weight checksum")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        names=z.namelist()
        if not all(re.fullmatch(r"[^/]+/(data\.pkl|data/\d+|version|byteorder|\.data/serialization_id|\.format_version|\.storage_alignment)",s) for s in names):raise ValueError("unexpected checkpoint layout")
        payload=z.read(next(s for s in names if s.endswith("/data.pkl")))
        strings=[]
        for op,v,_ in pickletools.genops(payload):
            if op.name=="GLOBAL" and v not in ("torch._utils _rebuild_tensor_v2","torch FloatStorage","torch LongStorage","collections OrderedDict","torch DoubleStorage"):raise ValueError("foreign pickle class")
            if isinstance(v,str):
                if re.search(r"(?i)(/root/|/home/|[a-z]:\\|private.key|password|gh[pousr]_|auth.token|api.key|ssh-|https?://)",v):raise ValueError("non-public field")
                strings.append(v)
        if not ({"mm07-precision-v1","mm07-sensors-v1"} & set(strings)):raise ValueError("unrecognized model")
def refs():
    if not (O/"F/complete.json").exists() or (S/"HOLD").exists():raise RuntimeError("hold or MM07 not closed")
    opened=set()
    for f in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            target=os.readlink(f)
            if target.startswith(str(O)+"/"):opened.add(target)
        except OSError:pass
    for p in Path('/proc').glob('[0-9]*/maps'):
        try:
            for line in p.read_text(errors="ignore").splitlines():
                if str(O)+"/" in line:opened.add(line[line.index(str(O)):])
        except OSError:pass
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:args=p.read_bytes().split(b"\0")
        except (FileNotFoundError,ProcessLookupError):continue
        if any(v.startswith(b"scripts.mm07.") for v in args):raise RuntimeError("possible MM07 process")
    for base,pat in [(O/"L2","*/*/rung-*.json"),(O/"L3","*/rung-*.json"),(O/"L2","*/*/durable.json"),(O/"L3","*/durable.json"),(O/"gates","*.json"),(R/"plans","*.json"),(R/"queue","live.json"),(R/"ledger","budget.json")]:
        for p in base.glob(pat):
            for v in re.findall(rb'/root/autodl-tmp/mm07-20261203/L[23]/(?:[ABC]/170[1-3]|E[0-3])/deploy-u\d{7}\.pt|[a-f0-9]{64}',p.read_bytes()):opened.add(v.decode())
    return opened
def safe_pack(z,name,data):
    info=zipfile.ZipInfo(name,(2026,12,10,0,0,0));info.compress_type=zipfile.ZIP_STORED
    z.writestr(info,data)
def stage(i,group):
    out=S/"stage"/group["name"]
    with db() as c,atomic(out) as f,zipfile.ZipFile(f,"w") as z:
        for x in group["files"]:
            p,s=claim(x,c)
            b=p.read_bytes();verify_model(b,x)
            assert local(*location(x["path"]))[1]==s
            safe_pack(z,x["path"],b)
        safe_pack(z,"manifest.json",(json.dumps(dict(run="MM07-20261203",purpose="simulation intermediate deploy, no optimizer, not a frozen benchmark",**group),sort_keys=True)+"\n").encode())
    proof=dict(index=i,name=out.name,bytes=out.stat().st_size,sha256=sha(out),members=len(group["files"]),group=key(group))
    seal(S/"manifests"/f"{i:04}.json",proof)
    return proof
def retire(i,group,receipt):
    meta=read(S/"manifests"/f"{i:04}.json")
    assert all(meta[k]==receipt[k] for k in ("index","sha256","bytes","name","members","group")) and meta["group"]==key(group)
    assert receipt["tag"]==TAG and receipt["release_id"]==read(S/"binding.json")["release_id"]
    assert receipt["url"]=="https://github.com/kaiwen123-yang/dog-and-arm/releases/download/"+TAG+"/"+meta["name"]
    assert receipt["verified"] is True and receipt["readback_sha256"]==meta["sha256"] and isinstance(receipt["asset_id"],int)
    archive=S/"stage"/group["name"]
    assert archive.is_file() and sha(archive)==meta["sha256"]
    excluded=refs();events=S/"events.jsonl";count=0;total=0;retained=[]
    prior={e["path"] for e in (json.loads(l) for l in events.read_text().splitlines()) if e["state"]=="removed"} if events.exists() else set()
    before=shutil.disk_usage(R).free
    with db() as c:
        for x in group["files"]:
            if x["path"] in prior:continue
            p,ident=claim(x,c)
            if str(p) in excluded or x["sha256"] in excluded:
                retained.append(x["path"]);continue
            assert local_digest(p,ident)==x["sha256"]
            event=dict(**x,at=now(),asset=meta["name"],index=i,asset_id=receipt["asset_id"])
            append(events,event|dict(state="verified_before_remove"))
            remove_verified(*location(x["path"]),ident,x["sha256"])
            assert not p.exists()
            append(events,event|dict(state="removed"))
            count+=1;total+=x["bytes"]
    after=shutil.disk_usage(R).free
    done=receipt|dict(at=now(),removed=count,logical_bytes_removed=total,retained=retained,free_before=before,free_after=after)
    write(S/"done"/f"{i:04}.json",done)
    archive.unlink()
    return done
def main():
    op=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else 0
    with mutex(S/("stream-%04d.lock"%i if op=="stream" else "publish.lock"),True):
        groups=inventory()
        seal(S/"groups.json",groups)
        if op=="plan":
            with db() as c:
                for g in groups:
                    for x in g["files"]:claim(x,c)
            print(json.dumps(dict(packs=len(groups),members=sum(len(g["files"]) for g in groups),total=sum(x["bytes"] for g in groups for x in g["files"]),sha=sha(S/"groups.json"),initial=groups[0]["name"])))
            return
        if op=="status":
            done=[read(p) for p in sorted((S/"done").glob("*.json"))]
            print(json.dumps(dict(at=now(),total=len(groups),complete=len(done),completed_indices=sorted(x["index"] for x in done),next=next((j for j in range(len(groups)) if not (S/"done"/f"{j:04}.json").exists()),len(groups)),uploaded=sum(v["members"] for v in done),removed=sum(v["removed"] for v in done),logical_bytes_removed=sum(v["logical_bytes_removed"] for v in done),last=done[-1] if done else None)))
            return
        assert 0<=i<len(groups)
        group=groups[i];p=S/"stage"/group["name"]
        if (S/"HOLD").exists():raise RuntimeError("operator hold")
        if op=="stage":
            assert not (S/"done"/f"{i:04}.json").exists()
            if p.exists() and (S/"manifests"/f"{i:04}.json").exists():
                m=read(S/"manifests"/f"{i:04}.json");assert sha(p)==m["sha256"]
            else:m=stage(i,group)
            print(json.dumps(m))
        elif op=="stream":
            with p.open("rb") as f:shutil.copyfileobj(f,sys.stdout.buffer,1024*1024)
        elif op=="apply":
            target=S/"done"/f"{i:04}.json"
            print(json.dumps(read(target) if target.exists() else retire(i,group,json.load(sys.stdin))))
        else:raise ValueError(op)
if __name__=="__main__":main()
