"""Render two new RZ simulations from their checked finite trajectories. No additional physics or GPU."""
import json, subprocess as sp, pathlib as P,concurrent.futures as cf,hashlib
D=P.Path(__file__).resolve().parent
study=json.loads((D/'seed_plan.json').read_bytes())['study']
code=r"""
from pathlib import Path
import numpy as np, mujoco as mj, json, os,hashlib,sys,subprocess as sp
from PIL import Image,ImageDraw,ImageFont
from scripts.multimodal.obs_native import appearance
root=Path('/root/autodl-tmp'); folder=root/study
scene=json.loads((folder/'scenes.json').read_bytes())[i];side=scene['side']
r=json.loads((folder/'results'/f'{i}-RZ.json').read_bytes())
path=folder/'traces'/f'{i}-RZ.npz'
assert r['full'] and hashlib.sha256(path.read_bytes()).hexdigest()==r['trace_sha256']
z=np.load(path,allow_pickle=False);q=z['qpos'];v=z['qvel'];w=z['signals'];n=len(w)
m=mj.MjModel.from_binary_path(str(root/'mm09-20261210/B/native-models'/(side+'.mjb')))
appearance(m,scene);data=mj.MjData(m)
opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
l=font(23);s=font(17);big=font(35);teal='#69ddc5';gray='#c1d3df';gold='#ffba7e'
end=[a['end_step']for a in r['events_log']]
events='Approach|Settle|Reach|Grasp|Open|Hold|Release|Retract|Wait|Stow|Reverse|Final|Complete'.split('|')
proc=sp.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','10','-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','frag_keyframe+empty_moov','-f','mp4','pipe:1'],stdin=sp.PIPE)
def plot(d,arr,bounds,limit,col):
 x,y,hi,width,height=bounds
 for ratio in [0.,.5,1.]:d.line((x,y+ratio*height,x+width,y+ratio*height),fill='#2c475a',width=1)
 x0=max(0,limit-4000)
 a=arr[x0:limit:5]
 if len(a)>2:
  line=[(x+width-(len(a)-j)*width/800,y+height-(height*min(hi,max(0.,val))/hi))for j,val in enumerate(a)]
  d.line(line,fill=col,width=3)
with mj.Renderer(m,height=360,width=480) as renderer:
 for tick in list(range(0,len(q)-1,5))+[len(q)-1]:
  step=min(tick*10,n);time=step*.002;idx=max(0,step-1);phase=sum(x<=step for x in end)
  data.qpos[:]=q[tick];data.qvel[:]=v[tick];data.time=time;mj.mj_forward(m,data)
  im=Image.new('RGB',(1280,720),'#0c2535');d=ImageDraw.Draw(im)
  d.text((18,14),'M1    /    Piper H        '+side.upper()+'  '+str(scene['goal'])+' deg        #'+str(i).zfill(3)+'    RZ',font=l,fill='white')
  d.text((780,18),'MuJoCo 3.3.0    |    Privileged template    |    10 fps',font=s,fill=gray)
  for j,cam in enumerate(['p6_overview','wrist_rgbd']):
   renderer.update_scene(data,camera=cam,scene_option=opt)
   im.paste(Image.fromarray(renderer.render()),(16+j*489,65))
   d.text((23+j*489,433),['Whole robot','Wrist replay  /  not used by controller'][j],font=s,fill=gray)
  d.text((1000,68),f'{time:.3f} s',font=big,fill='white')
  d.text((1000,126),f'E{phase} / 12   {events[phase]}',font=l,fill=teal)
  for j in range(12):d.rectangle([1000+j*21,172,1016+j*21,184],fill=teal if j<phase else '#36556b')
  for j,(name,val) in enumerate([('Door angle',f'{w[idx,3]:.2f} deg'),('TCP error',f'{w[idx,1]*1e3:.2f} mm'),('Net door force',f'{w[idx,0]:.3f} N'),('Peak so far',f'{w[:idx+1,0].max():.3f} N')]):
   d.text((1000,207+j*56),name,font=s,fill=gray);d.text((1000,230+j*56),val,font=l,fill='white')
  d.text((24,486),'Door angle  /  0 to 30 deg',font=l,fill=teal)
  d.text((660,486),'Net force  /  0 to 3 N',font=l,fill=gold)
  plot(d,w[:,3],(24,530,30,590,110),step,teal);plot(d,w[:,0],(660,530,3,590,110),step,gold)
  d.text((24,669),'Last 8 s   |   Progress and peaks from the native 500 Hz trace   |   Simulation only   |   No real robot commands',font=s,fill=gray)
  proc.stdin.write(im.tobytes())
proc.stdin.close();assert proc.wait()==0
"""
cmd="cd /root/autodl-tmp/dog-and-arm-mm10-replan && source /root/autodl-tmp/mm10-replan-20261211/env.sh >/dev/null 2>&1 && export CUDA_VISIBLE_DEVICES='' LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && nice -n19 python -B -"
def render(i):
 b=sp.check_output(['ssh','-T','-o','ServerAliveInterval=30','d54',cmd],input=(f'i={i};study={repr(study)}\n'+code).encode())
 assert b[4:8]==b'ftyp'
 path=D/f'RZ_{i:03}.mp4';path.write_bytes(b);print(i,len(b),hashlib.sha256(b).hexdigest(),flush=True)
with cf.ThreadPoolExecutor(2)as ex:list(ex.map(render,[1,6]))
