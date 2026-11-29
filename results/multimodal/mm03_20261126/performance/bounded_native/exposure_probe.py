"""Build and verify one frozen pack; pilot checks use only registered MM03 training members."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,contextlib,datetime,fcntl,hashlib,importlib.util,json,os,resource,sys,time,zlib
import numpy as np,torch
from scripts.multimodal.mm03_launch import read,write,now
from learning.multimodal.wm_replay import PhysicalReplay as Reference
from learning.multimodal.world_model import VISION_DIM,PerceptualDynamics
from scripts.multimodal.train_wm import physical_loss
p=Path(__file__).resolve().parent;r=p.parents[1]
def load(name,source):
 spec=importlib.util.spec_from_file_location(name,p/source);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
cache_mod=load('learning.multimodal.mm03_exposure_cache','mm03_exposure_cache.py')
candidate=load('learning.multimodal._width_cache_probe','cache_replay_candidate.py').PhysicalReplay
device=torch.device('cuda:0')
torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(t):
 t=t.detach().contiguous().cpu();return sha(t.numpy().tobytes())
def make(folder,paths):
 folder=Path(folder);folder.parent.mkdir(parents=True,exist_ok=True)
 if folder.exists():raise FileExistsError(folder)
 start=time.monotonic();entries={};count=raw_bytes=0;written_hash=hashlib.sha256();read_hash=hashlib.sha256()
 with TemporaryDirectory(dir=folder.parent,prefix='.wm-exposures-build-') as tmp:
  work=Path(tmp);binfile=work/'features.bin'
  with binfile.open('xb') as stream,torch.no_grad():
   for i,path in enumerate(paths):
    path=Path(path)
    sig=cache_mod.image_source_stamp(path);n=len(np.load(path/'image_t.npy',allow_pickle=False,mmap_mode='r'))
    vec=cache_mod.encode_episode(path,device).cpu().contiguous().numpy()
    if vec.shape!=(n+1,VISION_DIM) or vec.dtype not in (np.float32,np.float64) or sig!=cache_mod.image_source_stamp(path):
     raise ValueError('Camera sources changed or layout was unexpected: '+str(path))
    raw=memoryview(vec).cast('B');compress=zlib.compress(raw,1);offset=stream.tell()
    if offset+len(compress)>4*2**30:raise RuntimeError('The optional derived cache exceeds its four-GiB limit')
    entries[str(path)]=dict(frames=n,source=sig,dtype=vec.dtype.str,offset=offset,length=len(compress),sha256=sha(raw))
    stream.write(compress);written_hash.update(compress);raw_bytes+=len(raw);count+=n
    if len(paths)>1000 and (i+1)%3000==0:print('packed',i+1,'/',len(paths),flush=True)
   stream.flush();os.fsync(stream.fileno())
  with binfile.open('rb') as stream:
   for name,v in entries.items():
    assert stream.tell()==v['offset'];blob=stream.read(v['length']);read_hash.update(blob);raw=zlib.decompress(blob)
    assert len(raw)==(v['frames']+1)*VISION_DIM*np.dtype(v['dtype']).itemsize and sha(raw)==v['sha256'],name
   assert stream.tell()==binfile.stat().st_size and read_hash.digest()==written_hash.digest()
  doc=dict(schema='mm03-camera-features-v1',abi=cache_mod.feature_abi(device),file_bytes=binfile.stat().st_size,entries=entries)
  index=work/'index.json'
  with index.open('x',encoding='utf-8') as f:json.dump(doc,f,separators=(',',':'));f.flush();os.fsync(f.fileno())
  checksum=sha(index.read_bytes());assert len(entries)==len(paths)
  # Rename the completed pair together on the same filesystem.
  os.rename(work,folder)
 return dict(directory=str(folder),manifest_sha256=checksum,episodes=len(paths),frames=count,raw_feature_bytes=raw_bytes,
             file_bytes=doc['file_bytes'],payload_sha256=read_hash.hexdigest(),index_bytes=(folder/'index.json').stat().st_size,all_members_verified=True,wall_s=time.monotonic()-start)
def check(model,mode,subset,folder,checksum):
 reader=cache_mod.FrozenExposures(folder,checksum,device) if mode=='cache' else None
 try:
  begin=time.monotonic()
  replay=(candidate(None,'train',device,episode_dirs=subset,direct_storage=True,indexed_exposures=True,exposure_cache=reader)
       if reader else Reference(None,'train',device,episode_dirs=subset,direct_storage=True,indexed_exposures=True))
  torch.cuda.synchronize(device);elapsed=time.monotonic()-begin
  if reader:assert reader.hits==len(subset) and reader.invalid==reader.misses==0
  def hashed_column(col):
   h=hashlib.sha256()
   for i in range(0,col.shape[0],8192):h.update(col[i:i+8192].detach().contiguous().cpu().numpy().tobytes())
   return h.hexdigest()
  tables={k:hashed_column(v) for k,v in replay.parts.items()}
  for k in ('base','end','prefix_p','prefix_prev','episode_index'):tables[k]=hashed_column(getattr(replay,k))
  original_determinism=torch.are_deterministic_algorithms_enabled()
  if mode=="reference" and not (p/'gradient_repeat_check.json').exists():
   gen0=torch.Generator(device=device).manual_seed(1701);ix0=replay.draw_starts(7,128,gen0,True);w0=replay.window(ix0,7)
   def grads():
    return torch.autograd.grad(physical_loss(model,w0),list(model.parameters()),allow_unused=True)
   g0,g1=grads(),grads()
   diffs=[float((u-v).abs().max()) for u,v in zip(g0,g1) if u is not None]
   write(p/'gradient_repeat_check.json',dict(at=now(),same_reference_batch=True,production_determinism=original_determinism,max_abs_gradient_difference=max(diffs),different_tensors=sum(t!=0 for t in diffs),diagnostic_gradient_evaluations=2,optimizer_updates=0))
  torch.use_deterministic_algorithms(True)
  for seed in (1701,1702,1703):
   gen=torch.Generator(device=device).manual_seed(seed);idx=replay.draw_starts(7,128,gen,True);win=replay.window(idx,7)
   loss=physical_loss(model,win);grads=torch.autograd.grad(loss,list(model.parameters()),allow_unused=True)
   tables[str(seed)]=dict(indices=digest(idx),windows={k:digest(v) for k,v in win.items()},loss=float(loss.detach()),
                           gradients=[None if g is None else digest(g) for g in grads],rng=digest(gen.get_state()))
  torch.use_deterministic_algorithms(original_determinism)
  return elapsed,tables
 finally:
  if reader:reader.close()
def main():
 a=argparse.ArgumentParser();a.add_argument('task',choices=('pilot','full'));args=a.parse_args()
 mp=read(r/'B/rounds/r69/members.json');paths=list(dict.fromkeys(mp['wm']))
 if args.task=='full':
  pilot=read(p/'cache_pilot.json')
  assert pilot.get('equivalent') and pilot.get('warm_faster_in_both_pairs')
  folder=r/'B'/'derived_exposures_r69';data=make(folder,paths)
  data.update(at=now(),source_membership=str(r/'B/rounds/r69/members.json'),extra_optimizer_updates=0,extra_native_substeps=0)
  write(p/'cache_build.json',data);print(data,flush=True);return
 chosen=[paths[i] for i in np.linspace(0,len(paths)-1,256).astype(int)]
 chosen=list(dict.fromkeys([mp['teachers'][0],mp['teachers'][-1],mp['recovery'][0],mp['recovery'][-1],*chosen]))
 ck=torch.load(r/'B/rounds/r68/wm/seed1701/wm.pt',map_location=device,weights_only=False)
 model=PerceptualDynamics(ck['width']).to(device);model.load_state_dict(ck['model']);model.eval()
 with TemporaryDirectory(dir=p,prefix='pilot-camera-') as temp:
  folder=Path(temp)/'cache';pack=make(folder,chosen);checks=None;times=[]
  for mode in ('reference','cache','cache','reference'):
   elapsed,h=check(model,mode,chosen,folder,pack['manifest_sha256']);times.append(elapsed)
   if checks is None:checks=h
   else:assert h==checks,(mode,[(k,checks[k]==h[k]) for k in h if h[k]!=checks[k]])
  write(p/'cache_pilot.json',dict(at=now(),pack={k:v for k,v in pack.items() if k!='directory'},order=['reference','cache','cache','reference'],seconds=times,
      equivalent=True,warm_faster_in_both_pairs=times[1]<.9*times[0] and times[2]<.9*times[3],checks_sha256=sha(json.dumps(checks,sort_keys=True).encode()),
      camera_features_computed_in_production_mode=True,deterministic_gradient_comparison=True,gradients_checked_per_mode=3,extra_optimizer_updates=0,extra_native_substeps=0))
  print('pilot',times,'bytes',pack['file_bytes'],flush=True)
if __name__=='__main__':main()
