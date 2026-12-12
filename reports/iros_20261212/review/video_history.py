"""Inventory MP4 revisions in the frozen 11-branch plus one-tag history.

Only the 6 deployment-only MP4s absent from both existing catalogs are read from GitHub.
They are streamed through memory without local copies. Reuse the checked CSV on rerun.
"""
import csv, hashlib, io, json, os
from pathlib import Path
import subprocess as sp
import cv2


out = Path(__file__).resolve().parent
early = out.parent / '犬臂协同复核'
repo = Path(os.getenv("DOG_GIT",r"D:\Codex\Storage\dog-and-arm-git-publish"))
os.environ.update(GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0')
git=lambda *a:sp.check_output(['git','-C',str(repo),*a])
refs=json.loads((early/'coverage_final.json').read_bytes())['heads']
heads=list(set(refs.values()))
deploy=refs['refs/heads/deploy/nx-piper-fixed-20261201']
rows=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
base=rows(early/'视频逐片索引.csv')
matched={i['git']:i for i in base}
extra={i['sha256']:i for i in rows(out/'video_mm09_additional.csv')}
for i in rows(early/'dogstore_MM09_media.csv'):
    if i['filetype']=='mp4':
        assert i['git_blob'] not in matched
        matched[i['git_blob']]=extra[i['sha256']]
suffixes=('.mp4','.webm','.avi','.mkv','.mov','.gif','.m4v','.mpg','.mpeg')
logs=git('log','--full-history','--raw','--no-abbrev','--no-renames','-m','--pretty=format:',*heads,
         '--',*[':(icase)*'+s for s in suffixes]).decode().splitlines()
paths={i.split()[3]:i.split('\t')[1] for i in logs if i.startswith(':') and i.split()[3]!='0'*40}
tips={}
for rev in heads:
    for record in git('ls-tree','-r','-z',rev).split(b'\0'):
        if record:
            meta,path=record.decode().split('\t',1)
            if path.lower().endswith(suffixes):
                tips.setdefault(meta.split()[-1],set()).add(path)
assert tips.keys()==paths.keys()
remaining=paths.keys()-matched.keys()
assert len(remaining)==6
cache=out/'video_deployment.csv'
if not cache.exists():
    checked=[]
    for k in sorted(remaining):
        path=paths[k]
        assert path.startswith('results/piper_desktop/') and path.endswith('.mp4')
        url=f'https://raw.githubusercontent.com/kaiwen123-yang/dog-and-arm/{deploy}/{path}'
        raw=sp.check_output(['curl.exe','-sfL','--max-filesize','12500000','--retry','2',url])
        assert hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()==k
        fp=io.BytesIO(raw)
        cap=cv2.VideoCapture(fp,cv2.CAP_FFMPEG,[])
        assert cap.isOpened()
        n=0
        while cap.grab():
            n+=1
        fps=cap.get(cv2.CAP_PROP_FPS)
        assert n==int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and fps>0
        cap.release()
        checked.append(dict(path=path,git=k,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                            nb_read_frames=n,avg_frame_rate=fps,duration=n/fps))
    with cache.open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(checked[0]))
        writer.writeheader()
        writer.writerows(checked)
deploy_rows=rows(cache)
assert remaining=={i['git']for i in deploy_rows}
matched.update({i['git']:i for i in deploy_rows})
assert len(set(i['sha256']for i in matched.values()))==len(matched)==len(paths)
print('revisions',git('rev-list','--count',*heads).strip().decode(),'distinct path/blob pairs across tips',sum(map(len,tips.values())))
print('distinct files',len(matched),'frames',sum(int(i['nb_read_frames'])for i in matched.values()),
      'duration_s',sum(float(i['duration'])for i in matched.values()))
print('deployment',len(deploy_rows),'frames',sum(int(i['nb_read_frames'])for i in deploy_rows),
      'duration_s',sum(float(i['duration'])for i in deploy_rows))
summary=dict(refs=refs,commits=int(git('rev-list','--count',*heads)),
             path_blob_pairs_across_tips=sum(map(len,tips.values())),
             total_unique_mp4=len(matched),total_frames=sum(int(i['nb_read_frames'])for i in matched.values()),
             total_seconds=sum(float(i['duration'])for i in matched.values()),file_extensions=sorted({Path(p).suffix for p in paths.values()}),
             distinct_media_by_group={'mm11':len({i['git']for i in base}),'recovery':len(extra),'deployment':len(deploy_rows)})
(out/'video_history.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
