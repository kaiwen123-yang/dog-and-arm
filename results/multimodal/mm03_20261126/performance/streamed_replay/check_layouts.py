from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,json,shutil
from scripts.multimodal.mm03_b_parallel import allocation,phase_capacity,GIB,HOST_HEADROOM,GPU_HEADROOM,stream_row_policy
from scripts.multimodal.mm03_launch import read,write,now
out=Path(__file__).resolve().parent;root=out.parents[1]
r,c=[read(out/f'rows_{n}.json') for n in ('reference','stream')]
wm,v=[read(out/f'wm_{n}.json') for n in ('reference','stream')]
for k in ('rows','episodes','membership_sha256','state_checks','schedules','batches','gradients'):assert r[k]==c[k],k
for k in ('rows','episodes','membership_sha256','arrays','batches','logical_bytes'):assert wm[k]==v[k],k
assert all(x['optimizer_updates']==x['native_substeps']==0 for x in (wm,v))
assert c['build_peak_anon_bytes']<.7*r['build_peak_anon_bytes'] and v['max_reserved_GiB']<.75*wm['max_reserved_GiB']
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
result=dict(at=now(),test_membership_round=56,membership_sha256=c['membership_sha256'],bc_decisions=c['rows'],bc_episodes=c['episodes'],
    bc_anon_peak_GiB=[r['build_peak_anon_bytes']/GIB,c['build_peak_anon_bytes']/GIB],bc_total_process_anon_peak_GiB=[r['process_peak_anon_bytes']/GIB,c['process_peak_anon_bytes']/GIB],
    bc_gpu_peak_GiB=[r['build_peak_cuda_reserved_bytes']/GIB,c['build_peak_cuda_reserved_bytes']/GIB],
    bc_build_seconds=[r['setup_s'],c['setup_s']],wm_decisions=v['rows'],wm_episodes=v['episodes'],wm_max_gpu_reserved_GiB=[wm['max_reserved_GiB'],v['max_reserved_GiB']],
    wm_build_seconds=[wm['build_s'],v['build_s']],registered_seeds=[1701,1702,1703],all_bc_tables_and_registered_row_orders_equal=True,
    all_wm_indexed_decision_fields_and_legal_windows_equal=True,all_sample_tensors_losses_gradients_and_rng_equal=True,
    additional_optimizer_updates=0,additional_native_substeps=0,source_sha={name:digest(out/name) for name in ('candidate.patch','production.patch','row_check.py','wm_check.py')})
checks={}
with TemporaryDirectory(dir=out) as tmp:
 probe=Path(tmp);policy=probe/'resources';policy.mkdir()
 for name in ('worker_targets.json','mapped_image_policy.json','compact_state_rows.json','phase_capacity_policy.json','direct_wm_storage.json'):
  shutil.copyfile(root/'resources'/name,policy/name)
 src=root/'B/rounds/r57';d=probe/'B/rounds/r57';d.mkdir(parents=True);member=d/'members.json';shutil.copyfile(src/'members.json',member)
 captured=read(src/'phase_capacity.json')
 for switch in (False,True):
  write(policy/'streamed_replay_rows.json',dict(enabled=switch,from_round=57,through_round=57))
  with patch('scripts.multimodal.mm03_b_parallel.host_memory',return_value=(0,captured['host_available_bytes'])),patch('scripts.multimodal.mm03_b_parallel.subprocess.check_output',return_value=str(captured['gpu_free_bytes']//2**20)):
   slots=allocation(probe,member,'r57')
  cap=read(d/'phase_capacity.json');assert slots==cap['slots'] and cap['streamed_storage'] is switch
  assert stream_row_policy(probe,member)==switch
  checks['candidate' if switch else 'previous']=cap
 assert checks['previous']['slots']==2 and checks['candidate']['slots']==3
 next_member=probe/'B/rounds/r58/members.json';assert not stream_row_policy(probe,next_member)
 h=cap['private_host_estimate_per_fit'];g=cap['wm_admission_gpu_bytes'];other=cap['gpu_estimate_other_fit'];device=max(g,other)+2*other
 assert phase_capacity(3,3*h+HOST_HEADROOM-1,10**15,h,g,other)[0]<3
 assert phase_capacity(3,10**15,device+GPU_HEADROOM-1,h,g,other)[0]<3
 assert phase_capacity(3,3*h+HOST_HEADROOM,device+GPU_HEADROOM,h,g,other)[0]==3
 for data in checks.values():
  data['membership']=str(src/'members.json')
result['replayed_round57_admission']=checks;result['unchanged_reserve_GiB']={'host':8,'GPU':12}
write(out/'layout_decision.json',result)
print('rows',result['bc_anon_peak_GiB'],'WM',result['wm_max_gpu_reserved_GiB'],'R57',[z['slots'] for z in checks.values()], 'WM slots',[z['wm_slots'] for z in checks.values()],flush=True)
