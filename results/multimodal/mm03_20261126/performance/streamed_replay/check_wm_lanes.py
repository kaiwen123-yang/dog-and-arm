from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import multiprocessing as mp,fcntl,json
from scripts.multimodal.mm03_b_parallel import GIB,GPU_HEADROOM,HOST_HEADROOM,indexed_wm_lanes,phase_capacity,wm_phase_slot
from scripts.multimodal.mm03_launch import read,write,now
out=Path(__file__).resolve().parent;root=out.parents[1]
cap=read(out/'layout_decision.json')['replayed_round57_admission']['candidate'].copy()
def acquire(s,free,admitted,release):
 with patch('scripts.multimodal.mm03_b_parallel.host_memory',return_value=(0,90*GIB)),patch('scripts.multimodal.mm03_b_parallel.subprocess.check_output',side_effect=lambda *args,**kw:str(free.value)):
  with wm_phase_slot(s) as direct:
   assert direct;admitted.set();release.wait()
ctx=mp.get_context('fork')
with TemporaryDirectory(dir=out) as tmp:
 test=Path(tmp);d=test/'B/rounds/r57';d.mkdir(parents=True);m=d/'members.json';write(m,read(root/'B/rounds/r57/members.json'))
 spec=dict(stage='wm',root=str(test),members=str(m),output=str(d/'wm/seed1701'))
 cap['membership']=str(m);write(d/'phase_capacity.json',cap)
 marker=test/'resources/paired_indexed_wm.json'
 old=cap['wm_admission_gpu_bytes'];assert indexed_wm_lanes(spec,cap,old,1)==(1,old)
 write(marker,dict(enabled=True,from_round=57,through_round=57))
 count,new=indexed_wm_lanes(spec,cap,old,1);assert count==2 and new<old
 assert new>1.3*read(out/'layout_decision.json')['wm_max_gpu_reserved_GiB'][1]*GIB
 _,tight=indexed_wm_lanes(spec,dict(cap,gpu_free_bytes=2*new+cap['gpu_estimate_other_fit']+GPU_HEADROOM-1),old,1)
 assert tight==old
 active=[ctx.Event() for _ in range(3)];done=[ctx.Event() for _ in range(3)]
 free=ctx.Value('q',99*1024);procs=[ctx.Process(target=acquire,args=(dict(spec,output=str(d/'wm'/f'seed{1701+i}')),free,active[i],done[i])) for i in range(3)]
 try:
  procs[0].start();assert active[0].wait(10)
  free.value=(GPU_HEADROOM+2*new-1)//2**20
  procs[1].start();assert not active[1].wait(1.2)
  free.value=99*1024;assert active[1].wait(5)
  procs[2].start();assert not active[2].wait(.6)
  done[0].set();assert active[2].wait(5)
 finally:
  for e in done:e.set()
  for p in procs:
   if p.pid:p.join()
 assert all(p.exitcode==0 for p in procs)
 write(out/'wm_gate_check.json',dict(at=now(),previous_bound_GiB=old/GIB,indexed_bound_GiB=new/GIB,wm_probe_peak_GiB=read(out/'layout_decision.json')['wm_max_gpu_reserved_GiB'][1],original_lanes=1,candidate_lanes=2,third_loader_waited=True,insufficient_live_vram_blocked_the_second_loader=True,cohort_limit_boundary_checked=True,unchanged_host_reserve_GiB=8,unchanged_gpu_reserve_GiB=12,extra_optimizer_updates=0,extra_native_steps=0))
 print('WM slot bounds',old/GIB,new/GIB,'observed',active[2].is_set())
