"""Audit older MP4s and decode local IROS files without copying full video to/from the host."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import cv2


out = Path(__file__).resolve().parent
historical = out.parent / "犬臂协同复核"
iros = out.parent / "IROS-腿臂协同开门"
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p:json.loads(p.read_bytes())
rows = lambda f:list(csv.DictReader(f.open(encoding="utf-8-sig")))
remote_code = r"""
import hashlib,json,subprocess,sys
from pathlib import Path
root = Path('/root/autodl-tmp/mm09-20261210').resolve()
for item in videos:
    p = (root/item['aliases']).resolve()
    assert p.is_relative_to(root) and p.name=='movie.mp4'
    b = p.read_bytes()
    assert len(b)==int(item['bytes'])
    assert hashlib.sha256(b).hexdigest()==item['sha256']
    assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==item['git_blob']
    r = subprocess.run(['ffprobe','-v','error','-threads','1','-select_streams','v:0','-count_frames',
       '-show_entries','stream=duration,nb_frames,nb_read_frames,avg_frame_rate,width,height,codec_name',
       '-of','json',str(p)],capture_output=True,check=True)
    d = json.loads(r.stdout)['streams'][0]
    assert not r.stderr and int(d['nb_frames'])==int(d['nb_read_frames'])>0
    print(json.dumps(dict(alias=item['aliases'],sha256=item['sha256'],**d)),flush=True)
"""


def main():
    old = rows(historical/"视频逐片索引.csv")
    unique = {r["sha256"]:r for r in old}
    for r in old:
        assert int(r["nb_frames"])==int(r["nb_read_frames"])>0 and r["errors"]=="0"
    extras = [r for r in rows(historical/"dogstore_MM09_media.csv") if r["filetype"]=="mp4"]
    assert not unique.keys() & {r["sha256"]for r in extras}
    countfile = out/"video_mm09_additional.csv"
    if not countfile.exists():
        cmd = ["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","-o","ServerAliveInterval=15",
               "d54","ionice -c3 nice -n 19 /root/miniconda3/bin/python -B -"]
        script = ("videos="+repr(extras)+"\n"+remote_code).encode("ascii")
        raw = subprocess.check_output(cmd,input=script)
        counted = [json.loads(row) for row in raw.decode("ascii").splitlines()]
        assert len(counted)==len(extras)
        with countfile.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(counted[0]))
            w.writeheader()
            w.writerows(counted)
    extra = rows(countfile)
    assert sorted(x['sha256']for x in extras)==sorted(x['sha256']for x in extra)
    data = {}
    for k,rr in (("mm11",list(unique.values())),("recovery_additional",extra)):
        data[k] = dict(unique_files=len(rr),frames=sum(int(r['nb_read_frames'])for r in rr),
                       duration_s=sum(float(r['duration'])for r in rr))
    data["mm11"]["paths"] = len(old)
    data["local_10fps"] = {}
    w = iros/"训练协同"/"D003"
    sidecar = read(w/"Recovery.json")
    assert sha(w/"Recovery.mp4")==sidecar["video_sha256"] and sha(w/"src"/"play_pair.py")==sidecar["script_sha256"]
    details = read(w/"D-summary.json")["details"]
    for side in ["left","right"]:
        meta=sidecar[side]
        d=details[meta["folder"].split("/")[-1]]
        assert d["trace"]==meta["trace_sha256"] and d["receipt"]==meta["result_sha256"]
        assert d["events"]==meta["events"] and d["root"]==meta["root"]
    rz = read(iros/"paired_receipts.json")["seed"]["rows"]
    for f in (w/"Recovery.mp4",iros/"RZ_001.mp4",iros/"RZ_006.mp4"):
        cap=cv2.VideoCapture(str(f))
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==10
        n=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape==(720,1280,3)
            n+=1
        assert n==int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if f.stem=="Recovery":
            assert n==sidecar["frames"]==(sidecar["last_step"]+49)//50
            end=sidecar["physical_duration_s"]
        else:
            i=int(f.stem.split("_")[1])
            r,=[r for r in rz if r["i"]==i and r["variant"]=="RZ"]
            assert n==1+(r["steps"]+49)//50
            end=r["steps"]*.002
        data["local_10fps"][f.name]=dict(sha256=sha(f),frames=n,encoded_s=n/10,sim_s=end)
    (out/"video_summary.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(data)


if __name__=="__main__":
    main()
