from pathlib import Path
import numpy as np, torch, json
from learning.multimodal.dataset import EpisodeDataset
from learning.multimodal.mm03_task import load_task_actor
from learning.multimodal.wm_replay import PhysicalReplay
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;r=p.parents[1];d=r/'B/rounds/r56';mp=read(d/'members.json')
torch.set_num_threads(1)
_,vocab,_=load_task_actor(d/'H9/seed1701/paired/full.pt','cpu')
paths=[Path(v) for v in (mp['teachers'][0],mp['teachers'][-1],mp['corrections'][0],mp['corrections'][-1])]
episodes=[(v,read(v/'metadata.json')) for v in paths]
ds=[EpisodeDataset(None,'train',vocab,'cpu',episodes=episodes,map_images=True,compact_rows=True,stream_rows=stream) for stream in (False,True)]
for key in ds[0].states:assert torch.equal(ds[0].states[key],ds[1].states[key]),key
ix=np.r_[ds[0].starts,np.array(ds[0].starts)+np.array(ds[0].lengths)-1]
assert all(torch.equal(t,ds[1].batch_rows(ix)[k]) for k,t in ds[0].batch_rows(ix).items())
sample=list(map(str,paths))+[mp['recovery'][0],mp['recovery'][-1]]
a,b=[PhysicalReplay(None,'train','cpu',episode_dirs=sample,direct_storage=True,indexed_exposures=x) for x in (False,True)]
mask=a.parts['fresh']
assert torch.equal(a.parts['vision'][mask],b.parts['vision'][mask])
for horizon in (1,7,32):
 ids=a.starts(horizon)[0][[0,-1]]
 left,right=a.window(ids,horizon),b.window(ids,horizon)
 for k in left: assert torch.equal(left[k],right[k]),(horizon,k)
write(p/'cpu_check.json',dict(at=now(),bc_cpu_tables_and_episode_boundary_batches_equal=True,wm_fresh_mask_index_equal=True,recovery_prefix_windows_equal=True,horizons=[1,7,32],actor_episodes=len(paths),wm_episodes=len(sample),extra_optimizer_updates=0,extra_physics_substeps=0))
