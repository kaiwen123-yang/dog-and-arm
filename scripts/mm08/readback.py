"""Read published bytes from an independent, temporary object store on D54."""
import subprocess,tempfile,os,sys
from scripts.mm08.io8 import *
def verify():
    base=Path("results/multimodal/mm08_20261210")
    meta=read(base/"recovery.json");files=meta["files"]+[dict(file="recovery.json",sha256=sha(base/"recovery.json"))]
    with tempfile.TemporaryDirectory(dir=R/"private") as td:
        env=os.environ.copy()
        ssh=subprocess.run(["git","config","--get","core.sshCommand"],capture_output=True,text=True)
        if ssh.returncode==0:env["GIT_SSH_COMMAND"]=ssh.stdout.strip()
        def git(*args,inp=None):return subprocess.check_output(["git","-C",td,*args],input=inp,env=env)
        url=subprocess.check_output(["git","remote","get-url","origin"]).decode().strip()
        assert url.endswith("kaiwen123-yang/dog-and-arm.git")
        git("init","-q");git("remote","add","origin",url)
        git("config","remote.origin.promisor","true");git("config","remote.origin.partialclonefilter","blob:none")
        git("fetch","-q","--depth=1","--no-tags","--filter=blob:none","origin","refs/heads/main")
        head=git("rev-parse","FETCH_HEAD").decode().strip()
        assert head==sys.argv[1],head
        tree={f.split(b"\t")[1].decode():f.split(b"\t")[0].split()[-1] for f in git("ls-tree","-rz",head,"--",str(base)).split(b"\0") if f}
        ids=[tree[str(base/x["file"])] for x in files]
        git("sparse-checkout","init","--no-cone")
        git("sparse-checkout","set","--no-cone","/"+str(base)+"/*")
        git("checkout","--quiet","--detach",head)
        total=0
        for x,h in zip(files,ids):
            b=git("cat-file","blob",h.decode())
            assert hashlib.sha256(b).hexdigest()==x["sha256"]
            total+=len(b)
        print("remote readback",head,total,len(files))
        write(R/"storage/github-verified.json",dict(at=now(),commit=head,count=len(files),bytes=total,sha256="all payloads plus recovery.json matched remote Git blobs",files=[x["file"] for x in files]))
if __name__=="__main__":verify()
