from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util,json,shutil,sys
from scripts.multimodal import mm03_b_parallel as new
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;r=p.parents[1]
spec=importlib.util.spec_from_file_location('scripts.multimodal._mm03_reference_allocation',p/'before_cost_admission.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
assert read(p/'wm_decision.json')['retained_two_loaders'] and read(p/'wm_decision.json')['valid']
cap=read(r/'B/rounds/r58/phase_capacity.json');G=2**30
with TemporaryDirectory(dir=p) as temp:
 probe=Path(temp);d=probe/'B/rounds/r58';d.mkdir(parents=True);m=d/'members.json';shutil.copyfile(r/'B/rounds/r58/members.json',m)
 (probe/'resources').mkdir()
 for n in ('worker_targets','mapped_image_policy','compact_state_rows','phase_capacity_policy','direct_wm_storage','streamed_replay_rows','paired_indexed_wm'):
  shutil.copyfile(r/f'resources/{n}.json',probe/f'resources/{n}.json')
 def alloc(mod,scope,host,gpu):
  with patch.object(mod,'host_memory',return_value=(0,int(host))),patch.object(mod.subprocess,'check_output',return_value=str(int(gpu)//2**20)):
   return mod.allocation(probe,m,scope)
 h,free=cap['host_available_bytes'],cap['gpu_free_bytes'];limits={}
 original=alloc(old,'r58',h,free);updated=alloc(new,'r58',h,free);precise=read(d/'phase_capacity.json')
 assert original==updated==3 and precise['verified_indexed_wm_budget'] and precise['wm_slots']<=2
 prior=alloc(old,'d23cost',h,free);after=alloc(new,'d23cost',h,free);cost=read(probe/'B/cost/phase_capacity.json')
 assert prior==1 and after==3 and cost['streamed_storage']
 host_min=3*cost['private_host_estimate_per_fit']+new.HOST_HEADROOM; gpu_min=3*cost['gpu_estimate_per_fit']+new.GPU_HEADROOM
 assert alloc(new,'d23cost',host_min-1,free)==2 and alloc(new,'d23cost',h,gpu_min-1)==2
 assert alloc(new,'d23cost',host_min,((gpu_min+2**20-1)//2**20)*2**20)==3
 for vram in (85,):
  a=alloc(old,'r58',h,vram*G);b=alloc(new,'r58',h,vram*G);limits[str(vram)]=[a,b]
  assert b==3 and a==2
 peaks=[read(f)['cuda_peak_reserved_MiB'] for n in (55,56,57) for f in (r/f'B/rounds/r{n}').glob('D23/seed*/bc/receipt.json')]
 assert len(peaks)==9 and max(peaks)*2**20<cost['gpu_estimate_per_fit']
 write(p/'future_admission_check.json',dict(at=now(),reference='R58 frozen membership and real admission-time RAM and GPU availability',old_cost_slots=prior,new_cost_slots=after,
   cost_gpu_per_fit_GiB=cost['gpu_estimate_per_fit']/G,cost_host_per_fit_GiB=cost['private_host_estimate_per_fit']/G,observed_nine_D23_BC_max_GPU_GiB=max(peaks)/1024,
   full_memory_three_seed_admission=[original,updated],quota_replays_GPU_GiB=limits,live_capsule_wm_limit=precise['wm_slots'],
   host_and_gpu_budget_edges_tested=True,extra_optimizer_updates=0,extra_physics_substeps=0,
   terminal_jobs_launched=0,terminal_candidates_frozen=(r/'B/candidate_freeze.json').is_file()))
 print('D23 cost historical comparison',prior,after,'fixed quota',limits,'terminal jobs',0)
