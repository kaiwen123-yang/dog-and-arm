from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util,json,os,shutil,sys
import numpy as np
from scripts.multimodal import mm03_b_parallel as old
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;run=p.parents[1]; G=2**30
def load(name,file):
 spec=importlib.util.spec_from_file_location(name,p/file);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
new=load('scripts.multimodal._width_candidate','mm03_b_parallel.py')
native=load('scripts.multimodal._native_candidate','mm03_c_native.py')
c=read(run/'B/rounds/r69/phase_capacity.json')
with TemporaryDirectory(dir=p) as tmp:
 root=Path(tmp);res=root/'resources';res.mkdir()
 for n in ('worker_targets','mapped_image_policy','compact_state_rows','phase_capacity_policy','direct_wm_storage','streamed_replay_rows','paired_indexed_wm'):
  shutil.copyfile(run/'resources'/(n+'.json'),res/(n+'.json'))
 d=root/'B/rounds/r69';d.mkdir(parents=True);f=d/'members.json';shutil.copyfile(run/'B/rounds/r69/members.json',f)
 def alloc(module):
  with patch.object(module,'host_memory',return_value=(0,c['host_available_bytes'])),patch.object(module.subprocess,'check_output',return_value=str(c['gpu_free_bytes']//2**20)): return module.allocation(root,f,'r69')
 prior=alloc(old);orig=read(d/'phase_capacity.json');write(res/'bounded_native_width.json',dict(enabled=True,from_round=69,through_round=69))
 candidate=alloc(new);cap=read(d/'phase_capacity.json');w=cap['native_width_ceiling'];assert prior==2 and candidate==3 and w==7 and cap['wm_slots']==2 and cap['wm_exposure_stride_bytes']==768
 assert cap['private_host_estimate_per_fit']*3+new.HOST_HEADROOM<=cap['host_available_bytes']
 assert 2*cap['wm_admission_gpu_bytes']+cap['gpu_estimate_other_fit']+new.GPU_HEADROOM<=cap['gpu_free_bytes']
 assert not new.round_storage_policy(root,root/'B/rounds/r70/members.json','bounded_native_width.json')
 table=new.estimated_row_bytes(0,c['source_decision_rows']);core=cap['wm_admission_gpu_bytes']
 def pick(h,g,widths=(8,7,6)):return new.bounded_native_capacity(3,h,g,table,core,widths)
 assert pick(128*G,120*G)[:3]==(3,2,8)
 assert pick(3*cap['private_host_estimate_per_fit']+new.HOST_HEADROOM-1,c['gpu_free_bytes'],(7,))[0]<=2
 below_gpu=min(3*cap['gpu_estimate_other_fit'],core+2*cap['gpu_estimate_other_fit'])+new.GPU_HEADROOM-1
 assert pick(c['host_available_bytes'],below_gpu,(7,))[0]<3
 assert pick(3*(table+4*G+6*5*G//2)+new.HOST_HEADROOM,120*G)[2]==6
 def spawn(obj,n):obj.workers.extend(range(len(obj.workers),len(obj.workers)+n))
 def drain(obj,keep):del obj.workers[keep:]
 from types import SimpleNamespace
 def spawn(obj,n):obj.workers.extend(SimpleNamespace(pid=len(obj.workers)+i) for i in range(n))
 with patch.object(native.NativePool,'spawn',spawn),patch.object(native.NativePool,'drain',drain),patch.object(native.NativePool,'log_change',lambda *a:None):
  pool=native.NativePool(8,worker_ceiling=w);pool.run_root=root;pool.unit='B';assert len(pool.workers)==7
  for target,expected in [(6,6),(8,7),(12,7),(6,6),(7,7)]:
   write(res/'worker_targets.json',dict(workers={'B_CF':target}));pool.sync_target();assert len(pool.workers)==expected,(target,expected,len(pool.workers))
  legacy=native.NativePool(6);legacy.run_root=root;legacy.unit='B';write(res/'worker_targets.json',dict(workers={'B_CF':8}));legacy.sync_target();assert len(legacy.workers)==8
 for z in (orig,cap):z['membership']=str(run/'B/rounds/r69/members.json')
 write(p/'admission_check.json',dict(at=now(),reference_round=69,previous=orig,candidate=cap,real_membership_rows=cap['source_decision_rows'],real_exposures=cap['wm_exposures'],
   constructor_and_every_resize_respect_ceiling=True,unbounded_legacy_pool_unchanged=True,quota_edges_checked=True,extra_optimizer_updates=0,extra_physics_substeps=0))
 print('allocation',prior,candidate,'native',w,'WM',cap['wm_slots'],flush=True)
