"""Exact retirement of two already migrated numeric B0 ZIPs. Requires all three receipts."""
from pathlib import Path
import ctypes, hashlib, json, msvcrt, os, shutil, sqlite3, subprocess, sys, tempfile, zipfile
from ctypes import wintypes as W
from scripts.mm08.b0_release import VOLUMES
def read(p):return json.loads(p.read_text(encoding="utf8"))
def hexfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    root=Path("H:/dog and arm");private=Path(sys.argv[1])
    helper=root/"00_目录与恢复/读取归档.py"
    assert hexfile(helper)=="2a3de353e410f2ec0d6a46cb3375189c3058da2ce57051e1abb3f30c6ab7c12a"
    check=read(private/"b0-restore-check.json")["volumes"]
    assert len(check)==2 and sum(x["physical_members"] for x in check)==1902
    log=(private/"restore-check.log").read_text(encoding="utf8")
    receipts={};tests=[]
    with sqlite3.connect((helper.parent/"20261124_B0/文件索引.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        for x in check:
            n=x["volume"];asset,size,h=VOLUMES[n]
            assert x["sha256"]==h and x["bytes"]==size and x["kinematic_frames"]==17 and x["paired_arrays"]>0
            assert n+" "+str(x["physical_members"])+" remote stream and CRC verified" in log
            a=read(private/f"confirmed-H-{n}.json")
            assert a["verified"] and a["readback_sha256"]==h and a["asset_id"]==asset
            fresh=json.loads(subprocess.check_output(["gh","api",f"repos/kaiwen123-yang/dog-and-arm/releases/assets/{asset}"]))
            assert fresh["state"]=="uploaded" and fresh["digest"]=="sha256:"+h and fresh["size"]==size
            p=root/f"02_第二开发平台历史数据/dog-and-arm-b0-contact/{n}.zip"
            arc=p.relative_to(root).as_posix()
            assert p.resolve()==p and p.stat().st_nlink==1 and hexfile(p)==h
            assert all(not z.is_symlink() and not z.is_junction() and not (z/".git").exists() for z in p.parents)
            count=db.execute("select count(*),count(distinct member) from files where archive=?",(arc,)).fetchone()
            assert count==(x["index_entries"],x["physical_members"])
            tests.append(db.execute("select host,path,sha256 from files where archive=? and path like '%/physics_step.npy' order by bytes limit 1",(arc,)).fetchone())
            receipts[n]=dict(path=p.name,bytes=size,sha256=h,asset_id=asset,url=a["url"],members=x["physical_members"],index_entries=x["index_entries"],destination="D54 mm08-20261210/storage/B0-hot and verified GitHub release",deleted=False)
    print("both zip groups fully verified",flush=True)
    if "--apply" not in sys.argv:return
    ledger=private/"h-retired.json"
    if ledger.exists():raise FileExistsError(ledger)
    k=ctypes.WinDLL('kernel32',use_last_error=True);create=k.CreateFileW
    create.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,W.LPVOID,W.DWORD,W.DWORD,W.HANDLE];create.restype=W.HANDLE
    outputs=dict(before=shutil.disk_usage(root).free,receipts=receipts)
    def save():
        with ledger.open("w",encoding="utf8") as f:json.dump(outputs,f,indent=2);f.flush();os.fsync(f.fileno())
    save()
    for n,a in receipts.items():
        p=root/f"02_第二开发平台历史数据/dog-and-arm-b0-contact/{n}.zip"
        assert p.resolve()==p and p.name==a["path"] and p.stat().st_nlink==1
        identity=p.stat()
        h=create(str(p),0x80010000,0,None,3,0x00200000,None)
        if h==W.HANDLE(-1).value:raise ctypes.WinError(ctypes.get_last_error())
        with os.fdopen(msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY),'rb') as f:
            current=os.fstat(f.fileno())
            assert os.path.samestat(current,identity) and current.st_size==a["bytes"] and current.st_nlink==1
            assert hashlib.file_digest(f,"sha256").hexdigest()==a["sha256"]
            flag=W.BOOLEAN(1)
            if not k.SetFileInformationByHandle(W.HANDLE(h),4,ctypes.byref(flag),ctypes.sizeof(flag)):raise ctypes.WinError(ctypes.get_last_error())
        assert not p.exists()
        a["deleted"]=True;save()
    outputs["after"]=shutil.disk_usage(root).free
    outputs["delta"]=outputs["after"]-outputs["before"];save()
    print("measured free delta",outputs["delta"],flush=True)
    with tempfile.TemporaryDirectory(dir=private) as tmp:
        for host,path,expected in tests:
            subprocess.run([sys.executable,"-B",str(helper),path,"--host",host,"--out",tmp],check=True)
            assert hexfile(Path(tmp)/host/path.lstrip("/"))==expected
    outputs["original_reader_restore_tests"]=len(tests);save()
    print("two restored sample files match",flush=True)
if __name__=="__main__":main()
