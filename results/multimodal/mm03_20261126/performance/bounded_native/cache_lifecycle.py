from pathlib import Path
from statistics import mean
import fcntl,hashlib,json,os,time
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;r=p.parents[1];config=r/'resources/frozen_wm_exposures.json'
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def release(build,why):
 directory=Path(build['directory']);expected=r/'B/derived_exposures_r69'
 if not directory.exists():return
 assert directory==expected and directory.resolve()==directory and not directory.is_symlink()
 assert set(f.name for f in directory.iterdir())=={'features.bin','index.json'}
 payload,index=directory/'features.bin',directory/'index.json'
 assert all(f.is_file() and not f.is_symlink() and f.stat().st_nlink==1 for f in (payload,index))
 assert digest(index)==build['manifest_sha256'] and digest(payload)==build['payload_sha256']
 with (r/'resources/allocation.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX);cfg=read(config)
  assert cfg.get('manifest_sha256')==build['manifest_sha256']
  write(config,dict(cfg,enabled=False,status='derived snapshot released',reason=why,at=now()))
  payload.unlink();index.unlink();directory.rmdir()
 write(p/'cache_cleanup.json',dict(at=now(),reason=why,bytes=build['file_bytes']+build['index_bytes'],only_derived_pack=True))
def run():
 while not (p/'cache_build.json').is_file():
  if (r/'B/completion.json').exists():return
  time.sleep(3)
 build=read(p/'cache_build.json');assert build['all_members_verified'] and build['file_bytes']<=4*2**30
 directory=Path(build['directory']);assert directory==(r/'B/derived_exposures_r69') and directory.resolve()==directory
 assert digest(directory/'index.json')==build['manifest_sha256'] and (directory/'features.bin').stat().st_size==build['file_bytes']
 assert read(p/'cache_pilot.json')['warm_faster_in_both_pairs'] and read(p/'cache_fallback_check.json')['changed_source_rejected']
 with (r/'resources/allocation.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  if config.is_file():
   cfg=read(config);assert cfg['manifest_sha256']==build['manifest_sha256'];number=cfg['from_round']
  else:
   largest=max(int(f.parent.name[1:]) for f in (r/'B/rounds').glob('r*/phase_capacity.json') if f.parent.name[1:].isdigit())
   number=max(71,largest+1)
   cfg=dict(enabled=True,from_round=number,through_round=number,reference_round=number,reference_seed=1702,
       directory=str(directory),manifest_sha256=build['manifest_sha256'],status='one-round comparison',at=now(),registration=str(p/'cache_registration.json'))
   write(config,cfg)
 write(p/'cache_activation.json',dict(at=now(),round=number,config=cfg,bytes=build['file_bytes']+build['index_bytes']))
 d=r/f'B/rounds/r{number:02d}';fs={s:d/f'wm/seed{s}/receipt.json' for s in (1701,1702,1703)}
 while not all(f.is_file() for f in fs.values()):
  if (r/'B/completion.json').is_file():
   release(build,'Run completed before the planned comparison');return
  time.sleep(3)
 rows={s:read(f) for s,f in fs.items()};notes={s:x.get('exposure_cache',{}) for s,x in rows.items()};ref=cfg['reference_seed'];cached=[s for s in rows if s!=ref]
 checks=dict(one_membership=len({x['members_file'] for x in rows.values()})==1,
   original_paid=all(x['paid']==x['retained']==1000 and x['rollback']==0 for x in rows.values()),
   identified_reference=notes[ref].get('reference') is True and all(notes[s].get('reference') is False for s in cached),
   complete_input_equality=all(notes[ref].get(k) and len({notes[s].get(k) for s in notes})==1 for k in ('features_sha256','decision_frames_sha256','decisions','exposures')),
   substantial_hits=all(notes[s].get('hits',0)>=.9*rows[s]['members'] and notes[s].get('invalid')==0 for s in cached))
 seconds={s:x.get('physical_replay_setup_s') for s,x in rows.items()}
 timed=all(isinstance(x,(float,int)) and x>0 for x in seconds.values())
 speed=seconds[ref]/mean(seconds[s] for s in cached) if timed else None
 effective=bool(timed and speed>=1/.90 and all(seconds[s]<seconds[ref] for s in cached))
 keep=all(checks.values()) and effective
 result=dict(at=now(),round=number,valid=all(checks.values()),checks=checks,retained=keep,setup_s_by_seed=seconds,
   reference_seed=ref,setup_throughput_ratio=speed,source_members=len(read(d/'members.json')['wm']),
   details=notes,average_cached_setup_s=mean(seconds[s] for s in cached) if timed else None,
   source_setup_s=seconds[ref],new_pack_bytes=build['file_bytes'],extra_optimizer_updates=0,extra_native_steps=0)
 with (r/'resources/allocation.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX);assert read(config)==cfg
  if keep:
   chosen=dict(cfg,status='selected',decision=str(p/'cache_decision.json'),at=now());chosen.pop('through_round',None);write(config,chosen)
  write(p/'cache_decision.json',result)
 print('cache comparison',number,seconds,speed,checks,'retained',keep,flush=True)
 if not keep:
  release(build,'Registered cache comparison ended without selection');return
 while not (r/'B/completion.json').is_file():time.sleep(45)
 release(build,'Registered MM03 run completed')
if __name__=='__main__':
 with (p/'cache_lifecycle.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
