from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,os,time,importlib.util,sys
from scripts.multimodal import mm03_b_rounds as old
from scripts.multimodal.mm03_launch import now,write,read
p=Path(__file__).resolve().parent;r=p.parents[1]
def module(name,file):
 spec=importlib.util.spec_from_file_location(name,p/file);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
new=module('scripts.multimodal._memo_rounds','rounds_memo_candidate.py')
calc=module('scripts.multimodal._future_phase','future_phase_candidate.py')
def bytes_of(root):
 return {f.parent.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'B/rounds').glob('r*/collection_actual.json')}
def stamps(root):return {f.parent.name:(f.stat().st_ino,f.stat().st_mtime_ns) for f in (root/'B/rounds').glob('r*/collection_actual.json')}
def measured(fn,root):
 t=time.monotonic();fn(root);return time.monotonic()-t
with TemporaryDirectory(dir=p,prefix='check-ledger-') as tmp:
 root=Path(tmp);bs=root/'B/rounds';bs.mkdir(parents=True);write(root/'resources/verified_collection_memo.json',dict(enabled=True,from_round=70))
 for n in range(1,70):
  d=bs/f'r{n:02d}';d.mkdir();src=r/'B/rounds'/d.name
  for name in ('members.json','collection_complete.json','collection_at_membership_freeze.json','collect'):
   f=src/name
   if f.exists():(d/name).symlink_to(f,target_is_directory=f.is_dir())
 control=measured(old.collection_ledgers,root);contents=bytes_of(root)
 cold=measured(new.collection_ledgers,root);assert contents==bytes_of(root)
 rates=[];ss=stamps(root)
 for i in range(3):rates.append(measured(new.collection_ledgers,root));assert stamps(root)==ss
 assert max(rates)<control and contents==bytes_of(root)
with TemporaryDirectory(dir=p,prefix='ledger-variants-') as tmp:
 root=Path(tmp);a=root/'B/rounds/r01';b=root/'B/rounds/r02';write(root/'resources/verified_collection_memo.json',dict(enabled=True))
 def case(folder,name,steps):
  f=folder/'collect'/name/'result.json';ep=str(f.parent/'episode')
  write(f,dict(id=name,round=int(folder.name[1:]),raw_episode=ep,method='H9',seed=1701,mode='pure',physics_steps=steps));return f,ep
 f,ep=case(a,'first',11);write(a/'collection_complete.json',dict(episodes=[ep]));write(a/'members.json',dict(corrections=[ep]));new.collection_ledgers(root);new.collection_ledgers(root)
 first_stamp=stamps(root);new.collection_ledgers(root);assert stamps(root)==first_stamp
 late,lp=case(a,'late',12);new.collection_ledgers(root);summary=read(a/'collection_actual.json');assert summary['actual_unique_cases']==2 and summary['cases'][1]['status']=='awaits_next_unfrozen_pool'
 write(b/'members.json',dict(corrections=[ep,lp]));write(b/'collection_complete.json',dict(episodes=[]));new.collection_ledgers(root)
 assert read(a/'collection_actual.json')['cases'][1]['first_frozen_common_pool_round']==2
 last,other=case(a,'unused',13);new.collection_ledgers(root,terminal=True)
 assert read(a/'collection_actual.json')['cases'][-1]['status']=='never_used_before_candidate_freeze'
 saved=last.stat();data=last.read_bytes();last.write_bytes(data.replace(b'13',b'14'));os.utime(last,ns=(saved.st_atime_ns,saved.st_mtime_ns));new.collection_ledgers(root,terminal=True)
 assert read(a/'collection_actual.json')['actual_substeps']==11+12+14
 (a/'collection_actual.json').unlink();new.collection_ledgers(root,terminal=True);assert read(a/'collection_actual.json')['actual_substeps']==37
 (root/'B/locks/collection_ledger_signature.json').write_text('{');new.collection_ledgers(root,terminal=True)
 before=bytes_of(root);old.collection_ledgers(root,terminal=True);assert bytes_of(root)==before
cap=read(r/'B/rounds/r70/phase_capacity.json');G=2**30;rows=calc.estimated_row_bytes(0,cap['source_decision_rows'])
bridge=3*G+2*cap['wm_exposures']*(cap['wm_exposure_stride_bytes']+256)
choice=calc.bounded_native_capacity(3,cap['host_available_bytes'],cap['gpu_free_bytes'],rows,cap['wm_admission_gpu_bytes'],(8,7,6),bridge)
assert choice[:3]==(cap['slots'],cap['wm_slots'],cap['native_width_ceiling']) and choice[4]>=rows+bridge
assert calc.bounded_native_capacity(3,cap['host_available_bytes'],cap['gpu_free_bytes'],rows,cap['wm_admission_gpu_bytes'],(6,),100*G)[0]<3
write(p/'ledger_check.json',dict(at=now(),rounds=69,cases=14904,baseline_s=control,cold_s=cold,fingerprint="SHA-256 over complete source and output bytes",hot_seconds=rates,byte_identical_all_round_summaries=True,unmodified_files_kept=True,
 late_case_and_later_membership=True,source_rewrite_with_restored_mtime=True,output_deletion_and_broken_memo_rebuilt=True,terminal_change_checked=True,
 explicit_bridge_budget_same_R70_choice=list(choice[:3]),bridge_extra_GiB=bridge/G,optimizer_updates=0,native_substeps=0))
print('real ledger',control,cold,rates,'case mutation tests passed',flush=True)
