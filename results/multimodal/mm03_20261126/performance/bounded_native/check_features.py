from pathlib import Path
import importlib.util,sys,torch
from learning.multimodal.wm_replay import PhysicalReplay as Reference
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;r=p.parents[1];mp=read(r/'B/rounds/r69/members.json')
s=importlib.util.spec_from_file_location('learning.multimodal._wm_width_check',p/'wm_replay.py');m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
members=[mp['teachers'][0],mp['teachers'][-1],mp['corrections'][0],mp['corrections'][-1],mp['recovery'][0],mp['recovery'][-1]]
torch.set_num_threads(1)
a=Reference(None,'train','cpu',episode_dirs=members,direct_storage=True,indexed_exposures=True)
b=m.PhysicalReplay(None,'train','cpu',episode_dirs=members,direct_storage=True,indexed_exposures=True,exposure_stride_limit=768)
for k in a.parts:assert torch.equal(a.parts[k][:],b.parts[k][:]),k
for k in ('base','end','episode_index','prefix_p','prefix_prev'):assert torch.equal(getattr(a,k),getattr(b,k)),k
for h in (1,7,32):
 starts=a.starts(h)[0];ix=starts[torch.linspace(0,len(starts)-1,48).long()]
 assert all(torch.equal(x,b.window(ix,h)[k]) for k,x in a.window(ix,h).items())
try:m.ExposureRows(torch.zeros((2,180),dtype=torch.float64),4,2,768)
except ValueError:pass
else:raise AssertionError('Unbudgeted FP64 exposure admitted')
m.ExposureRows(torch.zeros((2,180),dtype=torch.float64),4,2,1536)
write(p/'feature_check.json',dict(at=now(),matched_all_fields=True,matched_windows=[1,7,32],episode_count=len(members),FP32_feature_bytes=720,FP64_feature_bytes=1440,unbudgeted_dtype_blocked_before_allocation=True,extra_optimizer_updates=0,extra_physics_substeps=0))
