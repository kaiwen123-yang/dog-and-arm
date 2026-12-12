"""Read-only visualization of selected D54 state histories. No re-integration, no archive downloads."""
import os,ssl,subprocess as sp,pathlib as P,json,zlib,base64
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
D=P.Path(__file__).resolve().parent
studies={key:json.loads((D/(key+'_plan.json')).read_text(encoding='utf-8'))['study'] for key in ('seed','transfer')}
src=r"""
from pathlib import Path
import json,mujoco as mj,numpy as np,base64,zlib,hashlib
from scripts.multimodal.obs_native import appearance
from PIL import Image
from io import BytesIO
root=Path('/root/autodl-tmp')
ans={}
def render(i,side,clock):
 s=json.loads((root/studies['transfer']/'scenes.json').read_text())[i];assert s['side']==side
 m=mj.MjModel.from_binary_path(str(root/'mm09-20261210/B/native-models'/(side+'.mjb')))
 appearance(m,s);data=mj.MjData(m)
 opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
 result={}
 with mj.Renderer(m,height=225,width=300)as scene:
  for key in ['RC','FX','RT','RZ']:
   f=root/studies['seed' if key=='RZ'else 'transfer']
   r=json.loads((f/'results'/f'{i}-{key}.json').read_text())
   path=f/'traces'/f'{i}-{key}.npz'
   assert hashlib.sha256(path.read_bytes()).hexdigest()==r['trace_sha256']
   z=np.load(path,allow_pickle=False);q=z['qpos'];v=z['qvel'];w=z['signals']
   assert len(q)==len(v)==r['decisions']+1
   # Show four states indexed by physical time or the terminal state. A terminal sample may precede a full 20 ms tick.
   eph=[a['end_step'] for a in r['events_log']]
   picks=[int(np.ceil(x/10))for x in clock(r,w)]
   images=[]
   for j in picks:
    j=min(j,len(q)-1);k=min(j*10,len(w))
    data.qpos[:]=q[j];data.qvel[:]=v[j];data.time=k*.002;mj.mj_forward(m,data)
    ims=[]
    for cam in ['p6_overview','wrist_rgbd']:
     scene.update_scene(data,camera=cam,scene_option=opt);ims.append(scene.render().copy())
    b=BytesIO();Image.fromarray(np.hstack(ims)).save(b,format='JPEG',quality=89)
    y=w[k-1];images.append(dict(t=k*.002,step=k,terminal=k==len(w),door=float(y[3]),tcp=float(y[1]*1000),force=float(y[0]),phase=sum(x<=k for x in eph),image=base64.b64encode(b.getvalue()).decode()))
   result[key]=dict(events=eph,trace=r['trace_sha256'],images=images,summary=dict(full=r['full'],peak=r['peak'],steps=r['steps'],failure=r['failure']))
 return result
for i,side in [(1,'pull'),(6,'push')]:
 ans[i]=render(i,side,lambda r,w:[r['events_log'][1]['end_step'],int(r['switch_tick']*10) if r['switch_tick'] else int(w[:,1].argmin())+1,int(w[:,0].argmax())+1,len(w)])
print(base64.b64encode(zlib.compress(json.dumps(ans).encode())).decode())
"""
cmd="cd /root/autodl-tmp/dog-and-arm-mm10-replan && source /root/autodl-tmp/mm10-replan-20261211/env.sh >/dev/null 2>&1 && export CUDA_VISIBLE_DEVICES='' LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && nice -n19 python -B -"
raw=sp.check_output(['ssh','-T','d54',cmd],input=('studies='+repr(studies)+'\n'+src).encode())
doc=json.loads(zlib.decompress(base64.b64decode(raw)))
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
ft=font(23);big=font(33);sm=font(19)
for case,records in doc.items():
 sheet=Image.new('RGB',(2420,1348),'#f3f6f5');draw=ImageDraw.Draw(sheet)
 draw.text((18,10),('拉门 25°'if case=='1'else'推门 15°')+'   /   新起点 '+case.zfill(3)+'     ·     左为全机，右为腕部视角     ·     画面为仿真状态重绘，未输入控制器',fill='#123a40',font=big)
 for j,k in enumerate(['停稳确认后','模板进入开门段','全程最大净力所在控制拍末','本次轨迹终点']):draw.text((10+604*j,71),k,fill='#185d60',font=ft)
 for n,(variant,r) in enumerate(records.items()):
  for j,a in enumerate(r['images']):
   x=4+j*604;y=110+n*308
   im=Image.open(BytesIO(base64.b64decode(a.pop('image'))));sheet.paste(im,(x,y))
   draw.rectangle((x,y+225,x+599,y+303),fill='#102D39')
   draw.text((x+10,y+233),f"{variant}    {a['t']:.3f} s     E{a['phase']}    门角 {a['door']:.2f}°"+("    终止"if a['terminal'] else ''),font=ft,fill='#ffffff')
   note=f"末子步 TCP误差 {a['tcp']:.2f} mm   净力 {a['force']:.2f} N"
   if j==2:note+=f"   峰值 {r['summary']['peak']:.2f} N"
   draw.text((x+10,y+268),note,font=sm,fill='#a5e4ce')
 sheet.save(D/('case_'+case.zfill(3)+'.jpg'),quality=89)
(D/'image_clocks.json').write_text(json.dumps(doc,indent=1),encoding='utf8')

