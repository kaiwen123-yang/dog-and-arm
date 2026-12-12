"""Read paired native traces and render their actual recorded states at 1x.

No World, policy, renderer sensor, or mj_step. Each frame uses the latest
complete 2 ms meter interval ending at its saved joint-state timestamp.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
from functools import lru_cache

import numpy as np
from PIL import Image,ImageDraw,ImageFont

BASE = Path('/root/autodl-tmp')
T = Path(os.environ.get('T', BASE/'iros-train-20261212-01a26974'))
V = Path(os.environ.get('V', BASE/'iros-track-20261212-01a26974'))
W = Path(os.environ.get('W', BASE/'iros-stages-20261212-01a26974'))
MODELS = {'pull':'3b9160d484ea482c6eb0dc052e8ae9d229eeb3994db396e099ad5551cff07bba',
          'push':'aff5f6c36db21d33b948c6d492e524fb7f529d17cdd72d3ff456b5c7ab05af2b'}
PHASES = ('Approach','Settle','Reach handle','Grasp','Open','Hold door',
          'Release','Retract arm','After release','Stow','Back away','Final stop','Complete')
LABELS = {'hold':'Hold only','recover':'Clear and recheck','K':'K   /   Baseline',
          'A':'A   /   Start','B':'B   /   Tracking','C':'C   /   Deceleration',
          'AB':'AB   /   Start + tracking','AC':'AC   /   Start + deceleration',
          'BC':'BC   /   Tracking + deceleration','ABC':'ABC   /   All three stages'}
WIDTH,HEIGHT = 1280,720
VIEW_W,VIEW_H = 608,384
INK,PANEL,LINE = '#0b1926','#142738','#365165'
FG,MUTED,TEAL,BLUE,AMBER,RED = '#f3f7fa','#b1c9d8','#76e2c1','#93c7ff','#ffd091','#ff9c91'

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def locate(s):
    bits = Path(s).parts
    if len(bits)==3 and bits[0] in ('V','W'):
        p = {'V':V,'W':W}[bits[0]].joinpath(*bits[1:])
    else:
        p = Path(s)
    p = p.resolve()
    require(p.parent.parent in (V.resolve(),W.resolve()),'expected V/run/job or W/run/job')
    return p

class Track:
    def __init__(self,path,label=None):
        self.path = locate(path)
        plan_file = self.path.parent/'plan.json'
        plan = read(plan_file)
        r = self.result = read(self.path/'result.json')
        job = self.job = r['job']
        require(r['key']==self.path.name and job==plan['jobs'][r['key']],'job/plan mismatch')
        require(r['plan']==digest(plan_file),'plan digest mismatch')
        require(r['oracle'] is False,'expected simulated onboard track')
        require(r['trace']==digest(self.path/'trace.npz'),'trace digest mismatch')
        self.scene = plan['scenes'][job['scene']]
        self.side = self.scene['side']
        self.goal = self.scene['goal']
        require(self.side+str(self.goal)==r['task'],'task mismatch')
        self.load = float(plan['friction'][job['load']])
        self.mode = str(job.get('mode') or job['controller'])
        self.label = label or LABELS.get(self.mode,self.mode)
        with np.load(self.path/'trace.npz',allow_pickle=False) as f:
            self.q,self.v,self.sig = (f[k] for k in ('qpos','qvel','signals'))
        d,n = r['decisions'],r['steps']
        self.n = n
        require(0<n and d==(n+9)//10 and self.sig.shape==(n,26),'native step count')
        require(self.q.shape==(d+1,32) and self.v.shape==(d+1,31),'joint clock')
        require(all(np.isfinite(x).all() for x in (self.q,self.v,self.sig)),'nonfinite trace')
        self.ends = np.array([e['end_step'] for e in r['event_log']],dtype=int)
        require(len(self.ends)==r['events'] and np.all(np.diff(self.ends)>0)
                and all(0<i<=n for i in self.ends),'event sequence')
        require(r['full']==(len(self.ends)==12 and r['first_failure'] is None),'E12 mismatch')
        if r['full']:
            require(self.ends[-1]==n,'terminal E12')
        else:
            require(r['first_failure']['step']==n,'terminal failure')
        self.peaks = np.maximum.accumulate(self.sig[:,1])
        require(abs(self.peaks[-1]-r['peak'])<1.e-6,'force peak')
        require(np.all(np.searchsorted(self.ends,np.arange(n),side='right')==self.sig[:,0]),'event clock')
        self.detail = r.get('detail') or {}
        self.cache = None

    def sample(self,clock):
        step = min(self.n,clock)
        require(0<=step<=self.n and (step==self.n or step%10==0),'unrecorded timestamp')
        tick = (step+9)//10
        count = int(np.searchsorted(self.ends,step,side='right'))
        return step,tick,count

    def description(self):
        r = self.result
        return dict(folder=str(self.path),job=self.job,label=self.label,steps=self.n,
                    events=r['events'],full=r['full'],first_failure=r['first_failure'],
                    endpoint_s=self.n/500,force_peak_N=float(self.peaks[-1]),
                    result_sha256=digest(self.path/'result.json'),plan_sha256=r['plan'],
                    trace_sha256=r['trace'],root=r['root'])

def clocks(first,last,fps):
    # Endpoint sampling: every encoded interval covers at most 1/fps seconds.
    # The last interval may end at a partial terminal step.
    stride = 500//fps
    require(fps in (5,10,25) and first>=0 and first%10==0 and last>first,'time window')
    return list(range(first+stride,last,stride))+[last]

def check_pair(a,b):
    require(a.path!=b.path and a.scene==b.scene and a.result['root']==b.result['root'],'different roots')
    require(a.load==b.load and a.job.get('fault')==b.job.get('fault'),'different physical settings or pulses')
    for x,y in ((a.q,b.q),(a.v,b.v)):
        require(np.array_equal(x[0],y[0]),'different initial states')

def failure_label(track):
    f = track.result['first_failure']
    msg = str(f['reason'])
    if msg=='grip_base_handle_or_load_limit':
        why = []
        if f['tcp_handle_m']>.005: why.append('TCP > 5 mm')
        if f['net_door_n']>6: why.append('force > 6 N')
        if f['station_error_m']>.02 or f['heading_error_deg']>2: why.append('base outside zone')
        return ' + '.join(why) or 'grip limit'
    return msg.replace('_',' ').replace(':',' / ')

def progress(track,step,count):
    if step==track.n:
        return ('Complete',TEAL) if track.result['full'] else ('Stopped   /   '+failure_label(track),RED)
    info = track.detail
    def seen(k):
        return info.get(k) is not None and int(info[k])*10<=step
    if seen('trigger') and not seen('retry'):
        if seen('accepted'):return 'Reauthorized',TEAL
        if seen('remeasured'):return 'Verifying clearance',AMBER
        if seen('cleared'):return 'Measuring again',AMBER
        if seen('start_return'):return 'Clearing arm',AMBER
        return 'Permission revoked   /   holding',AMBER
    if seen('retry') and count<4:
        return 'Retry   /   '+PHASES[count],TEAL
    return PHASES[count],FG

@lru_cache(None)
def font(px,bold=False):
    suffix='-Bold' if bold else ''
    return ImageFont.truetype(f'/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf',px)

def write(draw,x,y,s,px,color=FG,bold=False,width=None,align='left'):
    f=font(px,bold)
    if width is not None:
        while f.getlength(s)>width and px>12:
            px-=1
            f=font(px,bold)
        while f.getlength(s)>width:
            s=s[:-2]+'…'
    draw.text((x,y),s,font=f,fill=color,anchor='rt' if align=='right' else 'lt')

def dashboard(image,draw,x,t,clock,screen,color):
    step,tick,count=t.sample(clock)
    z=t.sig[step-1]
    ended=step==t.n
    draw.rectangle([x,72,x+VIEW_W-1,650],fill=PANEL)
    draw.rectangle([x,72,x+5,115],fill=color)
    write(draw,x+17,84,t.label,22,color,True,382)
    badge='FINAL' if ended else 'SIM'
    write(draw,x+592,87,f'{badge}    {step/500:.3f} s',18,MUTED,False,185,'right')
    image.paste(screen,(x,116))
    message,tone=progress(t,step,count)
    draw.rectangle([x,500,x+VIEW_W-1,549],fill='#193346')
    write(draw,x+16,514,f'E{count:02d} / 12',20,color,True)
    write(draw,x+594,514,message,20,tone,True,455,'right')
    # The last solved interval is always displayed, including a partial last control cycle.
    active=int(z[0]) in (4,5)
    tcp=z[2]*1000
    values=[('DOOR',f'{z[3]:.2f}°',FG),('TCP GAP',f'{tcp:.3f} mm' if tcp<10 else f'{tcp:.1f} mm',
                RED if active and tcp>5 else FG),('NET FORCE',f'{z[1]:.3f} N',RED if active and z[1]>6 else FG),
            ('PEAK TO DATE',f'{t.peaks[step-1]:.3f} N',AMBER)]
    for j,(name,val,c) in enumerate(values):
        left=x+(16,141,313,455)[j]
        write(draw,left,563,name,15,MUTED,True)
        write(draw,left,590,val,22,c,True,(117,157,133,142)[j])
    for i in range(12):
        xx=x+16+i*48
        draw.rectangle([xx,628,xx+42,635],fill=color if i<count else LINE)

def compose(tracks,images,clock,fps,camera,first,last):
    image=Image.new('RGB',(WIDTH,HEIGHT),INK)
    draw=ImageDraw.Draw(image)
    t=tracks[0]
    write(draw,24,20,f'M1 + Piper H     /     {t.side.upper()} {t.goal}°',27,FG,True,460)
    write(draw,530,25,f'Hinge friction loss   {t.load:.1f} N·m',19,MUTED)
    write(draw,1256,22,f'1×     {clock/500:.3f} s',24,FG,True,320,'right')
    for x,tr,screen,color in zip((24,648),tracks,images,(BLUE,TEAL)):
        dashboard(image,draw,x,tr,clock,screen,color)
    draw.rectangle([24,663,1255,666],fill=LINE)
    draw.rectangle([24,663,24+int(1231*(clock-first)/(last-first)),666],fill=TEAL)
    view='third-person' if camera=='p6_overview' else 'wrist'
    write(draw,24,683,f'MuJoCo   /   {view} replay   /   {fps} fps   /   500 Hz force log',17,MUTED)
    write(draw,1256,683,'Final panels stay at their recorded endpoint',17,MUTED,False,541,'right')
    return image

def camera_view(mj,renderer,m,data,opt,t,clock,camera):
    step,tick,_=t.sample(clock)
    if t.cache is not None:
        return t.cache
    data.qpos[:]=t.q[tick]
    data.qvel[:]=t.v[tick]
    data.time=step/500
    # Only recompute geometry and camera transforms. No dynamics are advanced.
    mj.mj_fwdPosition(m,data)
    renderer.update_scene(data,camera=camera,scene_option=opt)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
    im=Image.fromarray(renderer.render())
    if step==t.n:
        t.cache=im
    return im

def render(tracks,ts,meta,path):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('MUJOCO_GL')=='osmesa','source V/src/env.sh first')
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg with ffprobe required')
    import mujoco as mj
    from scripts.multimodal.obs_native import appearance
    require(mj.__version__=='3.3.0','native version')
    m=mj.MjModel.from_binary_path(meta['model_path'])
    appearance(m,tracks[0].scene)
    m.dof_frictionloss[m.joint('door_single_hinge').dofadr.item()]=tracks[0].load
    m.vis.quality.offsamples=0
    data=mj.MjData(m)
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    opt.geomgroup[3:]=0
    fps=meta['fps']
    cmd=['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{WIDTH}x{HEIGHT}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264',
         '-threads','1','-filter_threads','1','-preset','veryfast','-crf','19','-pix_fmt','yuv420p',
         '-movflags','+faststart','-f','mp4',str(path)]
    start=time.monotonic()
    with mj.Renderer(m,height=VIEW_H,width=VIEW_W) as view,sp.Popen(cmd,stdin=sp.PIPE) as p:
        for i,clock in enumerate(ts,1):
            images=[]
            for t in tracks:
                if images and np.array_equal(t.q[t.sample(clock)[1]],tracks[0].q[tracks[0].sample(clock)[1]]):
                    images.append(images[0])
                else:
                    images.append(camera_view(mj,view,m,data,opt,t,clock,meta['camera']))
            p.stdin.write(compose(tracks,images,clock,fps,meta['camera'],meta['first_step'],ts[-1]).tobytes())
            if i==1 or i%100==0 or i==len(ts):
                print(json.dumps(dict(frames=i,total=len(ts),elapsed_s=round(time.monotonic()-start,2))),flush=True)
        p.stdin.close()
        require(p.wait()==0,'encoding failed')
    stream=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,width,height,nb_frames,duration,avg_frame_rate,pix_fmt','-of','json',str(path)]))['streams'][0]
    require(stream['codec_name']=='h264' and stream['width']==WIDTH and stream['height']==HEIGHT
            and stream['pix_fmt']=='yuv420p' and int(stream['nb_frames'])==len(ts)
            and abs(float(stream['duration'])-len(ts)/fps)<.001,'encoded metadata')
    return stream

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--left',required=True)
    p.add_argument('--right',required=True)
    p.add_argument('--left-label')
    p.add_argument('--right-label')
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--end',type=float)
    p.add_argument('--fps',type=int,choices=(5,10,25),default=10)
    p.add_argument('--camera',choices=('p6_overview','wrist_rgbd'),default='p6_overview')
    p.add_argument('--output',type=Path)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    a,b=Track(args.left,args.left_label),Track(args.right,args.right_label)
    check_pair(a,b)
    tracks=(a,b)
    model=BASE/'mm09-20261210/B/native-models'/f'{a.side}.mjb'
    require(digest(model)==MODELS[a.side],'model digest')
    first=round(args.start*50)*10
    last=max(a.n,b.n)
    if args.end is not None:
        last=min(last,round(args.end*50)*10)
    ts=clocks(first,last,args.fps)
    for clock in ts:
        for t in tracks:
            t.sample(clock)
    meta=dict(role='playback only',speed=1,fps=args.fps,frames=len(ts),camera=args.camera,
              first_step=first,last_step=last,first_frame_step=ts[0],physical_duration_s=(last-first)/500,
              frame_clock='Sample at end of each frame interval. Cap at actual end and freeze terminal panels. No interpolation.',
              meter_clock='Latest 2 ms solved interval and running episode peak. Event count includes each completed event.',
              model_path=str(model),model_sha256=MODELS[a.side],new_physics_steps=0,
              left=a.description(),right=b.description())
    if args.check_only:
        print(json.dumps(meta,allow_nan=False))
        return
    require(args.output is not None,'--output required for rendering')
    out=args.output.resolve()
    require(out.parent==W.resolve()/'videos' and out.suffix=='.mp4','use W/videos/name.mp4')
    out.parent.mkdir(exist_ok=True)
    sidecar=out.with_suffix('.json')
    require(not out.exists() and not sidecar.exists(),'replay name already used')
    pending=out.with_suffix(f'.{os.getpid()}.partial')
    meta['stream']=render(tracks,ts,meta,pending)
    meta.update(video_sha256=digest(pending),script_sha256=digest(Path(__file__)),bytes=pending.stat().st_size)
    note=pending.with_suffix('.json.partial')
    with note.open('x') as fp:
        json.dump(meta,fp,indent=2,allow_nan=False)
    os.link(pending,out)
    os.link(note,sidecar)
    pending.unlink()
    note.unlink()
    print(json.dumps(dict(video=str(out),bytes=meta['bytes'],sha256=meta['video_sha256'])),flush=True)

if __name__=='__main__':
    main()
