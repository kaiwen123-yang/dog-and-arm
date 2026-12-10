"""Match the six retired H volumes to pinned Git objects without rematerializing the volumes."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,subprocess,sys,tempfile,json,sqlite3,os,time
root=Path("H:/dog and arm/00_目录与恢复")
out=Path(sys.argv[1])
pins=json.loads((root/"20261124_交付副本/源端释放.json").read_text(encoding="utf-8-sig"))["dev2"]["trees"]
entries=defaultdict(list)
for folder in ("20261124_B0","20261124_交付副本"):
    with sqlite3.connect((root/folder/"文件索引.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        for host,path,n,h,arc,member in db.execute("select host,path,bytes,sha256,archive,member from files where archive like '%/已交付工作树结果/%' or archive like '%dog-and-arm-b0-contact/0021.zip'"):
            base,sep,rel=path.partition("/results/")
            if host=="dev2":commit=pins[base]
            else:
                assert host=="autodl" and arc.endswith("0021.zip")
                commit="75f317a2a690a60b3b941da66572c501545e2128"
                rel=member.split("/results/",1)[1]
            assert sep and ".." not in Path(rel).parts
            entries[commit].append(("results/"+rel,n,h,Path(arc).name))
assert sum(map(len,entries.values()))==38173
with tempfile.TemporaryDirectory(prefix="readback-",dir=out) as temp:
    def run(*args,stdin=None):
        return subprocess.check_output(["git","-C",temp,"-c","http.version=HTTP/1.1",*args],input=stdin)
    run("init","--bare","-q");run("remote","add","origin","https://github.com/kaiwen123-yang/dog-and-arm.git")
    run("config","remote.origin.promisor","true");run("config","remote.origin.partialclonefilter","blob:none")
    def retry(*args,stdin=None):
        for i in range(5):
            try:return run(*args,stdin=stdin)
            except subprocess.CalledProcessError:
                if i==4:raise
                time.sleep(3*(i+1))
    retry("fetch","--no-tags","-q","--depth=1","--filter=blob:none","origin",*entries)
    objects=defaultdict(list)
    for commit,rows in entries.items():
        tree=run("ls-tree","-r","-z",commit,"--","results")
        mapping={r.split(b"\t",1)[1].decode():r.split(b"\t")[0].split()[-1].decode() for r in tree.split(b"\0") if r}
        for name,n,h,arc in rows:objects[mapping[name]].append((n,h,commit,arc))
    print("paths",sum(map(len,entries.values())),"blobs",len(objects),"bytes",sum(v[0][0] for v in objects.values()),flush=True)
    cache=out/"readback-verified.jsonl";done={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            v=json.loads(line);done[v["oid"]]=v["h"]
    groups=[];group=[];size=0
    for oid,refs in sorted(objects.items(),key=lambda t:(t[1][0][-1]!="0021.zip",t[1][0][0])):
        if oid in done and all(done[oid]==r[1] for r in refs):continue
        group.append(oid);size+=refs[0][0]
        if size>=30*1024**2 or len(group)>=1000:
            groups.append(group);group=[];size=0
    if group:groups.append(group)
    for ids in groups:
        req=('\n'.join(ids)+'\n').encode("ascii")
        retry("fetch","--quiet","--no-tags","--depth=1","--stdin","origin",stdin=req)
        with subprocess.Popen(["git","-C",temp,"cat-file","--batch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            for oid in ids:
                proc.stdin.write((oid+"\n").encode());proc.stdin.flush()
                a,b,c=proc.stdout.readline().split()
                assert a.decode()==oid and b==b'blob'
                remaining=int(c);digest=hashlib.sha256()
                while remaining:
                    data=proc.stdout.read(min(2**20,remaining));assert data;digest.update(data);remaining-=len(data)
                assert proc.stdout.read(1)==b"\n"
                h=digest.hexdigest()
                assert all(n==int(c) and expected==h for n,expected,_,_ in objects[oid]),oid
                done[oid]=h
            proc.stdin.close()
        assert proc.returncode==0
        with cache.open("a") as f:
            for oid in ids:f.write(json.dumps(dict(oid=oid,h=done[oid]))+"\n")
        print("verified",len(done),sum(len(v) for k,v in objects.items() if k in done),flush=True)
    result=dict(paths=sum(map(len,entries.values())),blobs=len(objects),verified_paths=sum(len(v) for k,v in objects.items() if k in done),commits={k:len(v) for k,v in entries.items()},volumes=dict(Counter(a for v in entries.values() for _,_,_,a in v)),new_deletions=0,
        provenance="Retired 2026-12-03. Streamed the pinned blobs and compared size plus SHA-256 against both source indexes.")
    (out/"verified-six.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)
