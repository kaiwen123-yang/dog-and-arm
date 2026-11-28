from pathlib import Path
from statistics import mean
import fcntl,json,time
from scripts.multimodal.mm03_launch import alive,now,read,write
from scripts.multimodal.mm03_elastic_trial import telemetry
out=Path(__file__).resolve().parent;root=out.parents[1];d=root/'B/rounds/r58';seeds=(1701,1702,1703)
def summaries():
 result={}
 for seed in seeds:
  p=d/f'wm/seed{seed}';log=p/'executions.jsonl'
  if not (p/'receipt.json').is_file() or not log.is_file():continue
  ended=[json.loads(l) for l in log.open() if l.endswith('\n')]
  ended=[v for v in ended if v.get('event')=='ended' and v.get('completed')]
  if not ended:continue
  e=ended[-1];receipt=read(p/'receipt.json');gate=read(p/'wm_storage_admission.json')
  if not gate or not receipt.get('indexed_exposures') or receipt['retained']!=receipt['paid'] or receipt['paid']!=1000 or receipt['rollback']!=0:
   raise ValueError('Incomplete or incompatible measured refresh')
  result[seed]=dict(start=e['started'],end=e['time'],seconds=e['time']-e['started'],paid=receipt['paid'],retained=receipt['retained'],
      members_file=receipt['members_file'],peak_reserved_MiB=e.get('cuda_peak_reserved_MiB'),rss_peak_kib=e.get('rss_peak_kib'),admission=gate)
 return result

def run():
 while not (d/'phase_capacity.json').is_file():
  if (root/'B/candidate_freeze.json').exists():return
  time.sleep(.4)
 cfg=root/'resources/paired_indexed_wm.json'
 if not cfg.is_file():raise ValueError('Optional trial was not enabled')
 original=read(cfg);cap=read(d/'phase_capacity.json')
 if cap.get('slots')!=3 or not cap.get('streamed_storage') or cap.get('wm_slots')!=1:raise ValueError('Regular layout differs from the registered 3-seed single-WM baseline')
 points=[]
 with (root/'B/locks/wm_phase_1.lock').open('a') as lease:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   if not alive(read(root/'status/B.json')):raise ValueError('Cohort is recovering; release the comparison reservation')
   points.append(telemetry())
   ready=summaries()
   if ready:
    if len(ready)!=1:raise ValueError('More than one refresh already completed')
    first=next(iter(ready));break
   time.sleep(1)
 write(out/'wm_first.json',dict(at=now(),seed=first,record=ready[first]))
 while len(ready)<3:
  points.append(telemetry());time.sleep(1);ready=summaries()
  if not alive(read(root/'status/B.json')):raise ValueError('Cohort is recovering')
 single=ready[first];pair=[r for s,r in ready.items() if s!=first]
 overlap=max(0,min(z['end'] for z in pair)-max(z['start'] for z in pair))
 pair_elapsed=max(z['end'] for z in pair)-min(z['start'] for z in pair)
 windows=[t for t in points if min(z['start'] for z in ready.values())<=t['t']<=max(z['end'] for z in ready.values())]
 assert windows and len({z['members_file'] for z in ready.values()})==1
 min_host=min(v['host_free_GiB'] for v in windows);min_gpu=min(v['gpu_free_GiB'] for v in windows)
 single_rate=60000/single['seconds'];dual_rate=120000/pair_elapsed
 checks=dict(expanded=all(z['admission'].get('indexed_wm_expansion') is True for z in ready.values()),
   single_isolated=all(z['start']>=single['end'] for z in pair),
   overlap=overlap>=.5*min(z['seconds'] for z in pair),
   no_oom=all(z['oom']==windows[0]['oom'] and z['oom_kill']==windows[0]['oom_kill'] for z in windows),
   reserves=min_host>=8 and min_gpu>=12)
 keep=all(checks.values()) and dual_rate>=1.05*single_rate
 with (root/'resources/allocation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);assert read(cfg)==original
  if keep:
   selected=dict(original,status='selected',at=now(),decision=str(out/'wm_decision.json'));del selected['through_round'];write(cfg,selected)
 write(out/'wm_decision.json',dict(at=now(),round=58,valid=all(checks.values()),retained_two_loaders=keep,checks=checks,first=first,records=ready,
      single_updates_min=single_rate,dual_updates_min=dual_rate,ratio=dual_rate/single_rate,overlap_s=overlap,pair_elapsed_s=pair_elapsed,
      min_host_free_GiB=min_host,min_gpu_free_GiB=min_gpu,mean_whole_gpu_pct=mean(t['gpu_util'] for t in windows),
      extra_optimizer_updates=0,extra_native_steps=0))
if __name__=='__main__':
 with (out/'wm_measure.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (out/'wm_decision.json').exists():
   try:run()
   except Exception as error:
    write(out/'wm_measurement_issue.json',dict(at=now(),detail=str(error),training_continues=True));raise
