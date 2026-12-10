"""Read-through recovery for two historical B0 volumes. Never cache archives locally."""
from pathlib import Path
import hashlib, io, subprocess, urllib.request, json, zipfile
VOLUMES={
    "0010": (859865394,137485364,"07e1d88cd4b44e88a27b53d93e62e9aff93142886b5de5fd12739b27a7b05e6c"),
    "0011": (859888222,151881986,"6d85fc28a1128fe8c62f2d5c8509397b59f81774448c6aec33e534a2992a13f8")}
def recovery_archive(arc,local):
    if local.is_file():return local
    n=Path(arc).stem
    if n not in VOLUMES or arc!=f"02_第二开发平台历史数据/dog-and-arm-b0-contact/{n}.zip":return local
    asset,size,sha=VOLUMES[n]
    def validate(b):
        if len(b)!=size or hashlib.sha256(b).hexdigest()!=sha:raise IOError("B0 volume digest")
        return io.BytesIO(b)
    for url in (f"https://api.github.com/repos/kaiwen123-yang/dog-and-arm/releases/assets/{asset}",
                f"https://github.com/kaiwen123-yang/dog-and-arm/releases/download/mm08-recovery-20261210/B0-contact-recovery-{n}.zip"):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"dog-arm-restorer","Accept":"application/octet-stream"})
            with urllib.request.urlopen(req,timeout=120) as stream:return validate(stream.read(size+1))
        except (OSError,ValueError):pass
    cmd="cat /root/autodl-tmp/mm08-20261210/storage/B0-hot/"+n+".zip"
    return validate(subprocess.check_output(["ssh","-T","-o","BatchMode=yes","d54",cmd]))
if __name__=="__main__":
    for n in VOLUMES:
        stream=recovery_archive(f"02_第二开发平台历史数据/dog-and-arm-b0-contact/{n}.zip",Path("__missing_b0__"))
        with zipfile.ZipFile(stream) as z:
            assert z.testzip() is None
            print(n,len(z.infolist()),"remote stream and CRC verified",flush=True)
