"""Bounded in-memory relay. gh supplies local auth. No archives written on the PC."""
import os,sys,json,time,subprocess,hashlib,io,urllib.request,urllib.error,urllib.parse,zipfile,ssl,msvcrt,http.client
from pathlib import Path
from datetime import datetime,timezone,timedelta
repo="kaiwen123-yang/dog-and-arm"
tag="mm08-recovery-20261210"
rid=476503110
base=f"https://api.github.com/repos/{repo}"
public=f"https://github.com/{repo}/releases/download/{tag}/"
wd=Path(sys.argv[1])
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
def log(s):print(now(),s,flush=True)
def get(p):return json.loads(Path(p).read_text(encoding="utf8"))
def save(p,v):
    tmp=p.with_suffix(".pending")
    with open(tmp,"w",encoding="utf8") as f:
        json.dump(v,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def sha(b):return hashlib.sha256(b).hexdigest()
def ssh(op,i=0,payload=None):
    assert op in ("status","stage","stream","apply") and type(i)==int and i>=0
    cmd=f"cd /root/autodl-tmp/dog-and-arm-mm08 && export PYTHONPATH=$PWD:$PWD/scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 && exec taskset -c 24 nice -n 16 ionice -c3 /root/autodl-tmp/.mm04-py312/bin/python -m scripts.mm08.ship_server {op} {i}"
    v=subprocess.check_output(["ssh","-T","-o","BatchMode=yes","-o","ServerAliveInterval=30","d54",cmd],input=json.dumps(payload).encode() if payload else b"")
    return v if op=="stream" else json.loads(v)
def api(url,body=None,raw=False):
    # Older gh.exe Windows text output mangles binary. Pass account auth only to GitHub,
    # drop it on signed asset redirects and never send it over the SSH transport.
    if urllib.parse.urlsplit(url).hostname not in ("api.github.com","uploads.github.com"):raise ValueError("untrusted origin")
    token=subprocess.check_output(["gh","auth","token","--hostname","github.com"],text=True).strip()
    req=urllib.request.Request(url,data=body,headers={"User-Agent":"dog-and-arm-MM08-recovery","Accept":"application/octet-stream" if raw else "application/vnd.github+json"})
    req.add_unredirected_header("Authorization","Bearer "+token)
    if body is not None:req.add_header("Content-Type","application/octet-stream")
    with urllib.request.urlopen(req,timeout=300) as f:
        if raw:
            if urllib.parse.urlsplit(f.geturl()).scheme!="https":raise ValueError("insecure readback")
            return f.read()
        return json.load(f)
def find(name):
    for i in range(1,11):
        a=api(f"{base}/releases/{rid}/assets?per_page=100&page={i}")
        for x in a:
            if x["name"]==name:return x
        if len(a)<100:break
def ship(meta,obtain):
    name=meta["name"];p=wd/(name+".transfer.json")
    a=None
    if p.exists():a=find(name)
    if a and a["state"]=="starter":
        # The worker owns an exclusive local lease. Remove only its own failed
        # upload placeholder. Never remove a published or digest-bearing asset.
        marker=get(p)
        assert marker["status"]=="uploading" and marker["hash"]==meta["sha256"] and marker["name"]==name
        assert a["size"] in (0,meta["bytes"]) and a["browser_download_url"]==public+name and not a.get("digest")
        fresh=api(f"{base}/releases/assets/{a['id']}")
        if fresh["state"]=="starter" and fresh["name"]==name and not fresh.get("digest") and fresh["browser_download_url"]==public+name:
            log("remove failed upload placeholder "+str(a["id"]))
            subprocess.run(["gh","api","-X","DELETE",f"repos/{repo}/releases/assets/{a['id']}"],check=True)
            a=None
        else:a=fresh
    if a is None:
        b=obtain()
        if sha(b)!=meta["sha256"] or len(b)!=meta["bytes"]:raise ValueError("transport hash mismatch")
        save(p,dict(name=name,status="uploading",hash=meta["sha256"],at=now()))
        log(f"upload {name} {len(b)}")
        a=api(f"https://uploads.github.com/repos/{repo}/releases/{rid}/assets?name="+urllib.parse.quote(name),body=b)
        del b
    if a["state"]!="uploaded" or a["size"]!=meta["bytes"] or a["browser_download_url"]!=public+name:raise ValueError("asset identity or state")
    if a.get("digest") and a["digest"]!="sha256:"+meta["sha256"]:raise ValueError("GitHub SHA conflict")
    save(p,dict(name=name,status="reading_back",asset_id=a["id"],at=now()))
    log("readback "+name)
    data=api(f"{base}/releases/assets/{a['id']}",raw=True)
    if sha(data)!=meta["sha256"] or len(data)!=meta["bytes"]:raise ValueError("readback mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if name.startswith("mm07-"):
            manifest=json.loads(z.read("manifest.json"));entries=manifest["files"]
            assert len(entries)==meta["members"] and manifest['name']==name
            assert len(z.infolist())==len(entries)+1 and set(z.namelist())=={x['path'] for x in entries}|{"manifest.json"}
            assert sha(json.dumps(dict(name=name,files=entries),sort_keys=True,separators=(",",":")).encode())==meta["group"]
            for x in entries:
                with z.open(x["path"]) as f:assert hashlib.file_digest(f,"sha256").hexdigest()==x["sha256"] and z.getinfo(x["path"]).file_size==x["bytes"]
        else:
            assert len(z.infolist())==meta["members"] and z.testzip() is None
    fresh=api(f"{base}/releases/assets/{a['id']}")
    assert fresh["state"]=="uploaded" and fresh["size"]==len(data) and fresh["browser_download_url"]==public+name
    assert fresh.get("digest")=="sha256:"+meta["sha256"]
    result=meta|dict(verified=True,readback_sha256=sha(data),release_id=rid,tag=tag,url=public+name,asset_id=a["id"],at=now())
    save(p,result);return result
def batch(i):
    log(f"stage {i}")
    meta=ssh("stage",i)
    receipt=ship(meta,lambda:ssh("stream",i))
    save(wd/f"verified-{i:04}.json",receipt)
    final=ssh("apply",i,receipt)
    save(wd/f"applied-{i:04}.json",final)
    log(f"applied {i} verified {final['members']} removed {final['removed']} bytes {final['logical_bytes_removed']}")
def h_volume(v):
    n=v["volume"]
    assert n in ("0010","0011")
    p=Path("H:/dog and arm/02_第二开发平台历史数据/dog-and-arm-b0-contact")/(n+".zip")
    if p.resolve()!=p or p.is_symlink():raise ValueError("aliased volume")
    receipt=ship(v|dict(name="B0-contact-recovery-"+n+".zip"),p.read_bytes)
    save(wd/("confirmed-H-"+n+".json"),receipt|dict(removed=False,reason="indexed recovery chain retained"))
    log(f"verified H {n} retained recovery source")
def run():
    kind=sys.argv[2]
    guard=(wd/("relay-"+("h" if kind=="h" else "d54")+".lock")).open("a+b")
    guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
    binding=api(f"{base}/releases/{rid}")
    assert binding["tag_name"]==tag and binding["html_url"]==public.replace("/download/","/tag/").rstrip("/")
    if kind=="h":items=[v for v in get(wd/"h-approved.json") if not (wd/("confirmed-H-"+v["volume"]+".json")).exists()]
    else:
        status=ssh("status");log(status)
        items=range(status["next"],min(status["total"],status["next"]+1) if kind=="one" else status["total"])
    for item in items:
        tries=0
        while True:
            if (wd/"HOLD").exists() or (wd/("HOLD-"+kind)).exists():return
            try:
                if kind=="h":h_volume(item)
                else:batch(item)
                break
            except (OSError,subprocess.CalledProcessError,urllib.error.URLError,http.client.HTTPException) as e:
                tries+=1
                log(f"network or transfer failure {type(e).__name__} status={getattr(e,'code',None)} retry={tries}")
                if getattr(e,"code",None) in (401,404) or tries>=15:raise
                time.sleep(min(180,4*2**tries))
    log("finished "+kind)
if __name__=="__main__":run()
