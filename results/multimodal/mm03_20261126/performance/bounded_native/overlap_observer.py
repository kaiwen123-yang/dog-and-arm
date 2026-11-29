"""Read immutable execution receipts and committed CF32 replay times for the early D23 comparison."""
from pathlib import Path
import json,subprocess,xml.etree.ElementTree as ET,time
from scripts.multimodal.mm03_launch import now,read,write
p=Path(__file__).resolve().parent;r=p.parents[1];d=r/'B/rounds/r71';a=read(p/'background_admitted_r71.json')
while not (p/'background_d23_r71.json').is_file():time.sleep(2)
z=read(p/'background_d23_r71.json');s0=z['began_epoch'];finish=z['ended_epoch']
first=min((d/f'H9-WM/seed{s}/paired/receipt.json').stat().st_mtime for s in a['paid'])
overlap=min(first,finish)-s0;assert overlap>150
def paid(start,end):
 by={}
 for i in (1701,1702,1703):
  f=d/f'H9-WM/seed{i}/paired/applied.jsonl';nums=[];subs=0
  if f.is_file():
   for line in f.read_text().splitlines():
    if not line.endswith('}'):continue
    v=json.loads(line);w=Path(v['shared_native_replay']).stat().st_mtime
    if start<=w<end:nums.append(v['update']);subs+=v['native_substeps']
  by[str(i)]=dict(n=len(nums),substeps=subs,first=min(nums,default=None),last=max(nums,default=None))
 dur=end-start;return dict(start=start,end=end,seconds=dur,by_seed=by,updates_min=60*sum(w['n'] for w in by.values())/dur,substeps_s=sum(w['substeps'] for w in by.values())/dur)
base=paid(s0-150,s0);during=paid(s0,s0+150);whole=paid(s0,s0+overlap)
parts=[]
for line in (r/'resources.jsonl').open():
 if line.endswith('\n'):
  v=json.loads(line)
  if s0<=v['time']<=finish:parts.append(v)
assert len(parts)>=10
# Discount all kernel overhead and shmem when counting reclaimable host file pages.
host=min((int(v['ram_limit_bytes'])-int(v['ram_bytes'])+int(v['memory_components_bytes']['file'])-int(v['memory_components_bytes']['shmem']))/2**30 for v in parts)
xml=ET.fromstring(subprocess.check_output(['nvidia-smi','-i','0','-q','-x']));rs=xml.findtext('.//fb_memory_usage/reserved','0 MiB').split()[0]
reserved=float(rs) if rs.replace('.','',1).isdigit() else 1024.
gpus=[v['gpu_name_usedMiB_totalMiB_utilPC'].split(',') for v in parts];gpu=min((float(row[-2].split()[0])-float(row[-3].split()[0])-reserved)/1024 for row in gpus)
mem={w.split()[0]:int(w.split()[1]) for w in Path('/sys/fs/cgroup/memory.events').read_text().splitlines()}
checks=dict(complete=all(w['paid']==w['retained'] for w in z['receipts'].values()),resource_samples=len(parts),reserve_host=host>=8,reserve_gpu=gpu>=12,
            oom=mem['oom'],oom_kill=mem['oom_kill'],wm_done_before_either_original_native='wm' in z['completed_before_either_incumbent'])
valid=checks['complete'] and checks['reserve_host'] and checks['reserve_gpu'] and not checks['oom'] and not checks['oom_kill']
selected=valid and checks['wm_done_before_either_original_native'] and during['updates_min']>=.85*base['updates_min'] and during['substeps_s']>=.85*base['substeps_s']
write(p/'gpu_overlap_decision.json',dict(at=now(),round=71,method='D23',seed=z['seed'],valid=valid,selected=selected,checks=checks,
    overlap_seconds=overlap,complete_stage_receipts_before_either_native=z['completed_before_either_incumbent'],first_native_completion_epoch=first,
    before_same_length=base,during_same_length=during,throughout_overlap=whole,reference_to_overlap_short_window_ratio=during['updates_min']/base['updates_min'],
    preparation_wall_seconds=z['group_seconds'],full_receipts=z['receipts'],sampled_host_free_conservative_GiB=host,sampled_gpu_free_conservative_GiB=gpu,
    min_coverage='Whole-group ordinary resource snapshots, all kernel memory left reserved; GPU driver reserve subtracted.',
    extra_optimizer_updates=0,extra_native_steps=0))
print(now(),checks,selected,'overlap',overlap,'before/during',base['updates_min'],during['updates_min'],'free',host,gpu,flush=True)
