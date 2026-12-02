"""Retain committed native PPO samples on the run volume, including already running workers."""
import ctypes
import os
from pathlib import Path
import select
import struct
import time
from scripts.multimodal.mm05_common import ROOT,SEEDS,write

LIB=ctypes.CDLL(None,use_errno=True)
CREATE=0x100;MOVED_TO=0x80;CLOSE_WRITE=0x8;DIRECTORY=0x40000000;OVERFLOW=0x4000
MASK=CREATE|MOVED_TO|CLOSE_WRITE


def keep(p):
    if p.name not in ("data.npz","pending.pt","full.pt"):return
    root=ROOT/"retained"
    target=root/p.relative_to(ROOT)
    try:
        if p.name=="full.pt":
            st=p.stat();target=target.parent/"versions"/f"{st.st_mtime_ns}-{st.st_ino}.pt"
        target.parent.mkdir(parents=True,exist_ok=True)
        os.link(p,target)
    except (FileExistsError,FileNotFoundError):pass


def run():
    import errno
    fd=LIB.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if fd<0:raise OSError(ctypes.get_errno(),"inotify_init1")
    watch={};visited=set()
    def tree(root):
        if not root.is_dir() or root in visited:return
        visited.add(root)
        wd=LIB.inotify_add_watch(fd,os.fsencode(root),MASK)
        if wd<0:raise OSError(ctypes.get_errno(),str(root))
        watch[wd]=root
        for p in root.iterdir():
            if p.is_dir() and not p.is_symlink() and p.name not in ("collector-cache","native-final","development","evaluation"):tree(p)
            elif p.is_file():keep(p)
    for top in (ROOT/"B",ROOT/"F/GPU"):tree(top)
    last=0
    while True:
        if select.select([fd],[],[],2)[0]:
            buf=os.read(fd,1024*1024);pos=0
            while pos<len(buf):
                wd,mask,_,n=struct.unpack_from("iIII",buf,pos);pos+=16
                name=os.fsdecode(buf[pos:pos+n].rstrip(b"\0"));pos+=n
                if mask&OVERFLOW:
                    visited.clear()
                    for top in (ROOT/"B",ROOT/"F/GPU"):tree(top)
                elif wd in watch:
                    p=watch[wd]/name
                    if mask&DIRECTORY:tree(p)
                    elif mask&(MOVED_TO|CLOSE_WRITE):keep(p)
        if time.monotonic()-last>=60:
            last=time.monotonic()
            # Drop watches for completed episode folders; no further writes occur after consumption.
            for wd,p in list(watch.items()):
                if p.name.startswith("episode") and (p.parent/"consumed.json").exists():
                    LIB.inotify_rm_watch(fd,wd);watch.pop(wd,None);visited.discard(p)
            write(ROOT/"F/retention-live.json",dict(watched=len(watch),active=True,path=str(ROOT/"retained"),large_assets="D54 same-volume hard links"))
            if (ROOT/"F/GPU-train.json").exists() and all((ROOT/f"B/{m}/{s}/block2/result.json").exists() for m in ("L05-BC","L05-PPO") for s in SEEDS):break
    os.close(fd);write(ROOT/"F/retention-complete.json",dict(active=False,path=str(ROOT/"retained")))
if __name__=="__main__":run()
