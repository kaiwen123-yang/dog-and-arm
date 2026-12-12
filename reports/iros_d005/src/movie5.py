"""Paired native D002 / D005 replay. No integration, trained weights or policy calls.

Segment spec: {"pair":"frozen05:forward","parts":6,"part":0}
Assembly spec: {"pair":"frozen05:forward","parts":6,"segments":["s0","s1",...]}
Each segment is a separate task. The single scheduler controls CPU concurrency.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

F,R,V=(Path(os.environ[k]) for k in ('F','R','V'))
J=F/'jobs'
W,H=1600,900
FPS=25
VW,VH=764,466
IW,IH=228,156
INK='#0a1622'
PANEL='#142739'
LINE='#30495b'
WHITE='#f1f6fa'
GREY='#b0c4d3'
MINT='#70e4c5'
BLUE='#9acaff'
RED='#ff9e91'
GOLD='#ffd584'
PHASES=('Approach','Settle','Reach handle','Grasp','Open','Hold door',
        'Release','Retract arm','Hold after release','Stow arm','Back away','Final stop','Complete')
MODELS={'pull':'3b9160d484ea482c6eb0dc052e8ae9d229eeb3994db396e099ad5551cff07bba',
        'push':'aff5f6c36db21d33b948c6d492e524fb7f529d17cdd72d3ff456b5c7ab05af2b'}


def read(p):
    return json.loads(p.read_bytes())


def save(p,x):
    tmp=p.with_suffix('.pending.json')
    with tmp.open('w') as f:
        json.dump(x,f,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def receipt(name):
    assert re.fullmatch('[a-zA-Z0-9_-]+',name)
    d=J/name
    r=read(F/'receipts'/(name+'.json'))
    assert r['result_sha']==sha(d/'result.json') and r['issued_sha']==sha(d/'issued.json')
    assert read(d/'issued.json')['spec_sha']==sha(d/'spec.json')
    return read(d/'result.json')


class Track:
    def __init__(self,d,label,scene,baseline):
        self.r=r=read(d/'result.json')
        self.label=label
        self.scene=scene
        self.base=baseline
        self.color=BLUE if baseline else MINT
        self.cache=None
        assert sha(d/'trace.npz')==r['trace']
        with np.load(d/'trace.npz',allow_pickle=False) as z:
            self.q,self.v,self.sig,self.u=(z[k] for k in ('qpos','qvel','signals','applied'))
            self.posture=np.zeros((len(self.u),2)) if baseline else z['low'][:,:2]
        self.n=r['steps']
        m=r['decisions']
        assert m==(self.n+9)//10 and len(self.u)==m
        assert self.q.shape==(m+1,32) and self.v.shape==(m+1,31) and self.sig.shape==(self.n,26)
        assert all(np.isfinite(x).all() for x in (self.q,self.v,self.sig,self.u,self.posture))
        self.ends=np.asarray([x['end_step'] for x in r['event_log']],int)
        assert len(self.ends)==r['events'] and np.all(np.diff(self.ends)>0)
        assert np.array_equal(np.searchsorted(self.ends,np.arange(self.n),side='right'),self.sig[:,0])
        if r['full']:
            assert len(self.ends)==12 and self.ends[-1]==self.n and not r['failure']
        else:
            assert r['first_failure']['step']==self.n
        self.peaks=np.maximum.accumulate(self.sig[:,1])
        assert abs(self.peaks[-1]-r['peak'])<1.e-6
        self.early=bool((r.get('entry') or {}).get('early'))
        self.early_ms=(int(self.ends[1])-10*r['entry']['tick'])*2 if self.early and len(self.ends)>1 else 0
        self.meta=dict(label=label,trace=r['trace'],result_sha=sha(d/'result.json'),steps=self.n,
                       duration_s=self.n/500,events=r['events'],full=r['full'],early=self.early,
                       early_ms=self.early_ms,peak_N=r['peak'],event_end_steps=self.ends.tolist(),
                       first_failure=r['first_failure'])

    def sample(self,clock):
        step=min(clock,self.n)
        assert step==self.n or step%10==0
        return step,(step+9)//10,int(np.searchsorted(self.ends,step,side='right'))


def pair(name):
    job,candidate=name.split(':')
    assert re.fullmatch('[a-zA-Z0-9_-]+',candidate)
    h=J/job
    r=receipt(job)
    m=r['meta']
    assert r['mode']=='full' and r['spec_sha']==sha(h/'spec.json')
    assert m==read(h/'native_plan.json') and m['decision']==sha(F/'src/decision.json')
    assert type(m['source']) is int and 0<=m['source']<12
    row=next(x for x in r['rows'] if x['id']==candidate)
    assert row['from_zero'] and row['origin']==0 and not row['truncated']
    panel=read(R/'src/panel.json')['K'][m['source']]
    base=V/panel['origin']/panel['key']
    plan=read(base.parent/'plan.json')
    old=read(base/'result.json')
    assert old['plan']==sha(base.parent/'plan.json') and not old['oracle']
    assert old['job']['controller']=='K' and old['job']==plan['jobs'][panel['key']]
    scene=plan['scenes'][old['job']['scene']]
    assert scene==m['scene'] and plan['friction'][old['job']['load']]==m['friction'] and m['damping']==.30
    assert row['K_trace']==panel['trace']==old['trace']==m['K_trace']
    assert old['root']==panel['root']==row['root']==m['root'] and old['task']==row['task']==m['task']
    left=Track(base,'D002    K baseline',scene,True)
    right=Track(h/candidate,'D005    '+candidate.replace('_',' ').title(),scene,False)
    assert right.r==row and row['prefix_equal']
    for x,y in ((left.q,right.q),(left.v,right.v)):
        assert np.array_equal(x[0],y[0])
    model=F.parent/'mm09-20261210/B/native-models'/(scene['side']+'.mjb')
    assert sha(model)==MODELS[scene['side']]
    end=max(left.n,right.n)
    clocks=list(range(0,end,500//FPS))+[end]
    meta=dict(pair=name,source=m['source'],root=m['root'],task=m['task'],friction_Nm=m['friction'],
              model_sha=MODELS[scene['side']],left=left.meta,right=right.meta,
              controller=row['cfg'],fps=FPS,width=W,height=H,frames=len(clocks),speed=1,
              duration_s=end/500,encoded_duration_s=len(clocks)/FPS,script_sha=sha(Path(__file__)),
              camera='Fixed overview and external TCP-following inset. Identical replay lighting on both sides.',
              sampling='Frame zero and each 40 ms recorded pose. Include the actual terminal pose. Shorter track freezes at its final sample. Meter values use the most recent completed 2 ms interval. Body commands use the preceding 20 ms target.')
    return (left,right),model,clocks,meta


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)


def text(d,x,y,s,size,color=WHITE,bold=False,right=False,limit=None):
    f=font(size,bold)
    if limit:
        while f.getlength(s)>limit and size>12:
            size-=1
            f=font(size,bold)
    d.text((x,y),s,fill=color,font=f,anchor='rt' if right else 'lt')


def reason(t):
    fault=t.r['first_failure']
    if fault['reason']=='grip_base_handle_or_load_limit':
        if fault['tcp_handle_m']>.005:
            return 'TCP gap > 5 mm'
        if fault['net_door_n']>6:
            return 'Force > 6 N'
        return 'Station limit'
    return fault['reason'].replace('_',' ')


class Cameras:
    def __init__(self,mj,m,wide,zoom):
        self.mj=mj
        self.m=m
        self.data=mj.MjData(m)
        self.wide,self.zoom=wide,zoom
        self.opt=mj.MjvOption()
        self.opt.sitegroup[:]=0
        self.opt.geomgroup[3:]=0
        self.tcp=m.site('p4_grasp').id
        self.cam=mj.MjvCamera()

    def view(self,renderer,center,angle,height,distance):
        cam=self.cam
        cam.lookat[:]=center
        cam.azimuth=angle
        cam.elevation=height
        cam.distance=distance
        renderer.update_scene(self.data,camera=cam,scene_option=self.opt)
        renderer.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW]=0
        renderer.scene.flags[self.mj.mjtRndFlag.mjRND_REFLECTION]=0
        return Image.fromarray(renderer.render())

    def frame(self,t,clock):
        if t.cache is not None:
            return t.cache
        step,i,_=t.sample(clock)
        a=self.data
        a.qpos[:]=t.q[i]
        a.qvel[:]=t.v[i]
        a.time=step/500
        self.mj.mj_fwdPosition(self.m,a)
        wide=self.view(self.wide,[.99,.18,.68],-58.,-19.,2.64)
        detail=self.view(self.zoom,a.site_xpos[self.tcp],-44.,-23.,.47)
        if step==t.n:
            t.cache=wide,detail
        return wide,detail


def dashboard(img,d,x,t,views,clock):
    step,tick,count=t.sample(clock)
    end=step==t.n
    frozen=end and not t.r['full']
    tone=RED if frozen else t.color
    d.rectangle((x,84,x+VW-1,808),fill=PANEL)
    d.rectangle((x,84,x+5,135),fill=tone)
    text(d,x+18,100,t.label,24,t.color,True,limit=400)
    stamp='FROZEN' if frozen else ('FINISH' if end else 'SIM TIME')
    text(d,x+VW-17,101,f'{stamp}    {step/500:.3f} s',21,tone,True,True,320)
    img.paste(views[0],(x,136))
    xx,yy=x+12,148
    d.rectangle((xx-2,yy-2,xx+IW+1,yy+IH+29),fill=INK,outline=tone,width=2)
    img.paste(views[1],(xx,yy))
    text(d,xx+9,yy+IH+7,'GRIPPER DETAIL',14,tone,True)
    if frozen:
        d.rectangle((x+VW-278,148,x+VW-12,220),fill='#481f27')
        text(d,x+VW-262,159,'STOPPED',18,RED,True)
        text(d,x+VW-262,188,reason(t),20,WHITE,True,limit=236)
    d.rectangle((x,602,x+VW-1,649),fill='#1e3548')
    text(d,x+17,616,f'{count:02d} / 12',21,tone,True)
    phase=PHASES[count]
    if count<12:
        phase=f'E{count+1}   '+phase
    if frozen:
        phase+='   ·   failed'
    text(d,x+VW-17,616,phase,21,tone if end else WHITE,True,True)
    for i in range(12):
        x0=x+17+i*61
        d.rectangle((x0,656,x0+54,662),fill=t.color if i<count else (RED if frozen and i==count else LINE))
    if step:
        z=t.sig[step-1]
        gap=1000*z[2]
        values=[f'{z[3]:.2f}°',f'{gap:.4f} mm' if gap<10 else f'{gap:.1f} mm',
                f'{z[1]:.3f} N',f'{t.peaks[step-1]:.3f} N']
        colors=[WHITE,RED if z[0] in (4,5) and gap>5 else WHITE,RED if z[0] in (4,5) and z[1]>6 else WHITE,GOLD]
        vx,wz=t.u[tick-1,:2]
        dz,pitch=t.posture[tick-1]
        command=f'v   {vx*1000:+.1f} mm/s      yaw   {wz*1000:+.1f} mrad/s      z   {dz*1000:+.1f} mm      pitch   {pitch*1000:+.1f} mrad'
    else:
        values=['—']*4
        colors=[GREY]*4
        command='Initial state'
    for k,(name,offset) in enumerate(zip(('DOOR ANGLE','TCP GAP','NET FORCE','PEAK FORCE'),(17,191,399,578))):
        text(d,x+offset,678,name,16,GREY,True)
        text(d,x+offset,705,values[k],24,colors[k],True,limit=(162,194,162,175)[k])
    d.line((x+17,744,x+VW-17,744),fill=LINE,width=1)
    text(d,x+17,754,'BODY COMMANDS',14,t.color,True)
    text(d,x+17,778,command,18,WHITE,limit=VW-34)


def compose(tracks,frames,clock,end,meta):
    image=Image.new('RGB',(W,H),INK)
    d=ImageDraw.Draw(image)
    t=tracks[0]
    text(d,26,15,'D005    /    M1 + Piper H',29,WHITE,True)
    text(d,27,54,'MUJOCO SIMULATION     ·     FRAME-ZERO REPLAY',15,MINT,True)
    text(d,565,17,f"{t.scene['side'].title()} {t.scene['goal']}°     ·     Hinge friction   {meta['friction_Nm']:.1f} N·m",23,WHITE,True)
    text(d,566,54,'Matched initial state, door and task limits',17,GREY)
    text(d,1574,17,f'1×     {clock/500:.3f} / {end/500:.3f} s',26,WHITE,True,True)
    text(d,1574,54,'25 fps     ·     500 Hz measurement log',17,GREY,False,True)
    for x,t,views in zip((24,812),tracks,frames):
        dashboard(image,d,x,t,views,clock)
    d.rectangle((24,824,1575,830),fill=LINE)
    d.rectangle((24,824,24+int(1551*clock/end),830),fill=MINT)
    text(d,25,851,'Open and hold limits    ·    TCP gap 5 mm    /    Net force 6 N',19,GREY)
    early=[(k,t.early_ms) for k,t in zip(('K','D005'),tracks) if t.early]
    if early:
        note='Permission before E2    ·    '+'    /    '.join(f'{k}   {v} ms' for k,v in early)
    else:
        note='Both controllers waited for the station to settle'
    text(d,1574,851,note,19,GOLD if early else GREY,True,True,820)
    return image


def stream(path,num):
    a=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))['streams']
    assert len(a)==1
    z=a[0]
    assert z['codec_name']=='h264' and z['pix_fmt']=='yuv420p' and (z['width'],z['height'])==(W,H)
    assert int(z['nb_frames'])==num and z['avg_frame_rate']=='25/1' and abs(float(z['duration'])-num/FPS)<.001
    return {k:z[k] for k in ('codec_name','pix_fmt','width','height','nb_frames','avg_frame_rate','duration')}


def render(d,tracks,model,times,meta,lo,hi,dest):
    import mujoco as mj
    from scripts.multimodal.obs_native import appearance
    assert mj.__version__=='3.3.0' and os.environ['MUJOCO_GL']=='osmesa'
    m=mj.MjModel.from_binary_path(str(model))
    appearance(m,tracks[0].scene)
    m.dof_frictionloss[m.joint('door_single_hinge').dofadr.item()]=meta['friction_Nm']
    m.vis.quality.offsamples=0
    m.vis.headlight.ambient[:]=.40
    cmd=['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24',
         '-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-an','-filter_threads','1',
         '-c:v','libx264','-threads','1','-preset','veryfast','-crf','18','-bf','0',
         '-pix_fmt','yuv420p','-video_track_timescale','25000','-movflags','+faststart',str(dest)]
    start=time.monotonic()
    with mj.Renderer(m,height=VH,width=VW) as wide,mj.Renderer(m,height=IH,width=IW) as zoom,sp.Popen(cmd,stdin=sp.PIPE) as p:
        cameras=Cameras(mj,m,wide,zoom)
        for index in range(lo,hi):
            clock=times[index]
            a,b=tracks
            left=cameras.frame(a,clock)
            if np.array_equal(a.q[a.sample(clock)[1]],b.q[b.sample(clock)[1]]):
                right=left
            else:
                right=cameras.frame(b,clock)
            p.stdin.write(compose(tracks,[left,right],clock,times[-1],meta).tobytes())
            if index==lo or (index-lo+1)%20==0 or index+1==hi:
                save(d/'progress.json',dict(pid=os.getpid(),frames=index-lo+1,total=hi-lo,clock_s=clock/500,
                     elapsed_s=time.monotonic()-start,physics_steps=0,training_updates=0))
        p.stdin.close()
        assert p.wait()==0


def assemble(d,spec,meta,dest):
    parts=spec['parts']
    names=spec['segments']
    assert len(set(names))==len(names)==parts
    listing=[]
    end=0
    for index,key in enumerate(names):
        r=receipt(key)
        path=J/key/'segment.mp4'
        assert r['metadata']==meta and r['part']==index and r['parts']==parts
        assert r['first']==end and r['last']>end and r['sha256']==sha(path)
        end=r['last']
        listing.append(f"file '{path}'")
    assert end==meta['frames']
    index=d/'segments.txt'
    index.write_text('\n'.join(listing)+'\n')
    sp.run(['ffmpeg','-nostdin','-loglevel','error','-n','-f','concat','-safe','0','-i',str(index),
            '-map','0:v:0','-c:v','copy','-video_track_timescale','25000','-movflags','+faststart',str(dest)],check=True)
    sp.run(['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','1','-i',str(dest),'-f','null','-'],check=True)


def main(key,d):
    assert __debug__ and d==J/key and not os.environ['CUDA_VISIBLE_DEVICES']
    assert read(d/'issued.json')['spec_sha']==sha(d/'spec.json')
    s=read(d/'spec.json')
    tracks,model,times,meta=pair(s['pair'])
    parts=s.get('parts',1)
    assert 1<=parts<=len(times)
    tmp=d/'encoding.mp4'
    if 'segments' in s:
        part=None
        lo,hi=0,len(times)
        name='movie.mp4'
        assemble(d,s,meta,tmp)
    else:
        part=s.get('part',0)
        assert 0<=part<parts
        lo=part*len(times)//parts
        hi=(part+1)*len(times)//parts
        name='segment.mp4' if parts>1 else 'movie.mp4'
        render(d,tracks,model,times,meta,lo,hi,tmp)
    info=stream(tmp,hi-lo)
    dest=d/name
    assert not dest.exists()
    tmp.replace(dest)
    result=dict(key=key,part=part,parts=parts,first=lo,last=hi,frames=hi-lo,
                metadata=meta,stream=info,file=name,sha256=sha(dest),bytes=dest.stat().st_size,
                physics_steps=0,training_updates=0,render_only=True)
    save(d/'result.json',result)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
