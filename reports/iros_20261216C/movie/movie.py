"""D54 matched-pair playback. No rollout or policy code. Camera setup adapted
from reports/iros_20261215/pull90_video.py. Chinese atlas follows balanced_video.py.
Run 'python -B movie.py labels' on Windows, then 'bash render.sh' in D54 movie/.
"""
import bisect
import hashlib
import json
import math
import os
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
import numpy as np
from PIL import Image, ImageFont, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = Path('/root/autodl-tmp/mm09-20261210')
W,H = 1280,800
BG,PANEL,LINE = '#09141F','#122535','#33485C'
WHITE,SOFT,GOOD,RED = '#F0F6FC','#AFC4D2','#7DE6BB','#FF796B'
COL = ('#FFBE77','#61D9F9')
KEYS = {908:('reopen0','shear4')}
TITLE = {908:'908 号  /  持续受阻后的恢复'}
LABEL = {908:('仅卸载后恢复','腕姿、侧移与运动分配')}
PHASE = {'open':'开启','hold':'保持','release':'释放','retreat_arm':'撤臂','post_release_hold':'放手后保持','stow':'收臂','retreat_base':'退车','final':'最终停车'}
NOTES = {908:['两组抓握与环境相同。4.220 秒开始施加额外阻力，约 10.72 秒撤完。',
    '11.732 秒右侧开始调整。请对比抓握深度、门角与机身运动。',
    '右侧已完成开门，进入保持、释放及退离。左侧仍在尝试推进。',
    '左侧开启超时，门角 11.51°。右侧在 44.690 秒完成开启，末角 59.72°，通过整程。']}
FOOT = 'M1 + Piper H 仿真    /    自开启起计时    /    20 ms 姿态抽帧    /    停止后保留最后一帧    /    单起点开发对照'
FOOT93 = 'M1 + Piper H 仿真    /    载荷每 2 ms 记录    /    姿态每 20 ms 记录并保持    /    瞬时卸载以曲线为准'
SMALL = ['门角','机身纵移','指 1 法向力','指 2 法向力','夹偏','开门时长','开启超时','整程通过','最后记录位姿',
         '第 1 指','第 2 指','同一抓持起点    /    拉门 60°','原速 1×','慢放 25 倍','双指法向力','开启后','姿态时刻',
         '已停止','暂停在终态','抓稳','判定超时','单指卸载','载荷采样','开启阶段最低指载荷','双指步数',
         FOOT,FOOT93,*PHASE.values()]
TEXTS = dict.fromkeys(SMALL,18)
for n in KEYS:
    TEXTS[TITLE[n]]=26
    TEXTS.update(dict.fromkeys(LABEL[n],21))
    TEXTS.update(dict.fromkeys(NOTES[n],21))


def labels():
    mask = Image.new('L',(1248,40*len(TEXTS)))
    draw = ImageDraw.Draw(mask)
    for i,(s,sz) in enumerate(TEXTS.items()):
        face = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if sz>=21 else '')+'.ttc',sz)
        assert draw.textlength(s, font=face) < 1244
        draw.text((1,40*i+20),s,font=face,anchor='lm',fill=255)
    mask.save(HERE/'labels.png',optimize=True)


@lru_cache(None)
def chinese(s):
    i = list(TEXTS).index(s)
    strip = ATLAS.crop((0,40*i,1248,40*i+40))
    return strip.crop((0,0,strip.getbbox()[2],40))


def zh(board,x,y,s,ink=WHITE,right=False):
    mask = chinese(s)
    if right:
        x-=mask.width
    board.paste(ink,(x,y-20,x+mask.width,y+20),mask)


@lru_cache(None)
def mono(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',size)


def num(d,x,y,s,color=WHITE,size=18,right=False):
    d.text((x,y),s,font=mono(size),fill=color,anchor='rm' if right else 'lm')


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def fmt(v):
    return f'{float(v):.2f}'


class Run:
    def __init__(self,n,key):
        stem = f'{key}-pull60-{n}-both-sustain-p6'
        self.r=r=read(ROOT/'receipts'/(stem+'.json'))
        assert r['id']==stem and r['env']==n and r['task']=='pull60' and r['applied_peak_Nm']>0
        for folder,fields,digest in [('films',['sample'],'physical_sha'),('contacts',['sample'],'contact_trace_sha'),
                                     ('snapshots',['x','door'],'trace_sha')]:
            with np.load(ROOT/folder/(stem+'.npz'),allow_pickle=False) as src:
                rows = [src[k] for k in fields]
            assert all(np.isfinite(a).all() for a in rows) and sha(b''.join(a.tobytes() for a in rows))==r[digest]
            if folder=='snapshots':self.gap=rows[1][:,4]
            if folder=='films':
                self.f=rows[0].astype(float)
            if folder=='contacts':
                self.c=rows[0].astype(float)
        assert self.f.shape[1]==69 and np.array_equal(self.f[:,0],np.arange(0,r['steps'],10))
        assert self.c.shape==(r['open_steps'],9) and np.array_equal(self.c[:,0],np.arange(r['open_steps']))
        self.open=r['opening']
        self.end=r['steps']-self.open
        self.drops=np.flatnonzero(self.c[:,7]==0).tolist()
        assert len(self.drops)==r['open_steps']-r['both_steps']
        s=self.f[self.f[:,65]==1]
        j=s[:,0].astype(int)-self.open
        assert np.allclose(s[:,60:62],self.c[j,5:7],atol=1.e-6)
        assert np.allclose(np.rad2deg(s[:,32]),self.c[j,8],atol=.0001)
        self.base=s[0,1:3]
        w,x,y,z=s[0,4:8]
        axis=np.array([1.-2*(y*y+z*z),2*(x*y+w*z)])
        self.axis=axis/np.linalg.norm(axis)
        self.ends=[round(t*500) for _,t in r['events']]
        self.phases=[p for p,_ in r['events']]+[r['last']]
        self.cache=None

    def pose(self,k,render,close):
        i=min((k+self.open)//10,len(self.f)-1)
        if self.cache is not None and self.cache[0]==i:
            return self.cache[1:]
        p=self.f[i]
        tick=int(p[0])-self.open
        assert tick>=0
        data.qpos[:]=p[1:33]
        mj.mj_fwdPosition(model,data)
        tip=data.site('p4_grasp').xpos.copy()
        hand=data.site('door_single_front_handle').xpos.copy()
        angle=math.degrees(p[32])
        phase=self.phases[bisect.bisect_right(self.ends,int(p[0]))]
        def frame(look,az,el,dist):
            cam.lookat[:]=look
            cam.azimuth,cam.elevation,cam.distance=az,el,dist
            render.update_scene(data,camera=cam,scene_option=opt)
            for flag in (mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION):
                render.scene.flags[flag]=0
            return Image.fromarray(render.render()).copy()
        detail=frame(tip,54+.72*angle,-28,.38 if close else .49)
        wide=detail if close else frame([.77,.16,.49],-67,-21,2.85)
        if not close:
            detail=detail.resize((282,158),Image.Resampling.LANCZOS)
        if tick<self.r['open_steps']:
            assert abs(1000*np.linalg.norm(tip-hand)-self.gap[tick])<.02
        self.cache=(i,wide,detail,tick,phase,angle,1000*float((p[1:3]-self.base)@self.axis),
                    float(1000*np.linalg.norm(tip-hand)),p[60:62])
        return self.cache[1:]


def pair(n):
    a,b=[Run(n,key) for key in KEYS[n]]
    for k in ('initial','opening','prefix','task','off_tick'):
        assert a.r[k]==b.r[k]
    assert a.r['case']['env']==b.r['case']['env']
    assert b.r['pass_strict']and not b.drops and not a.drops
    assert a.r['failure']=='timeout:open' and b.r['open_steps']==22345
    tick=b.r['recovery_trigger'][0]
    assert tick==5866 and np.array_equal(a.c[:tick],b.c[:tick])
    assert np.array_equal(a.f[a.f[:,0]<tick+a.open],b.f[b.f[:,0]<tick+b.open])
    return a,b

def panel(im,d,n,j,run,k,render):
    x=20+628*j
    col=COL[j]
    wide,detail,tick,phase,deg,dist,gap,fingers=run.pose(k,render,n==93)
    d.rounded_rectangle((x,63,x+611,706),radius=12,fill=PANEL)
    zh(im,x+14,91,LABEL[n][j],col)
    num(d,x+380,91,KEYS[n][j],SOFT,16,True)
    stopped=k>=run.end
    label=('整程通过' if run.r['pass_strict'] else '开启超时') if stopped else PHASE[phase]
    ink=(GOOD if run.r['pass_strict'] else RED) if stopped else WHITE
    zh(im,x+594,91,label,ink,True)
    im.paste(wide,(x,116))
    if stopped:
        d.rectangle((x,116,x+611,455),outline=ink,width=3)
        d.rounded_rectangle((x+12,129,x+282,165),6,fill=BG)
        zh(im,x+22,147,'最后记录位姿',ink)
        num(d,x+262,147,f'{tick*.002:.3f} s',ink,18,True)
    zh(im,x+13,480,'门角',SOFT)
    num(d,x+69,480,f'{deg:.2f}°',col,24)
    d.rounded_rectangle((x+180,476,x+529,484),4,fill=LINE)
    end=round(349*max(0,min(deg/60.,1.)))
    if end:
        d.rounded_rectangle((x+180,476,x+180+end,484),4,fill=col)
    num(d,x+593,480,'60°',SOFT,17,True)
    im.paste(detail,(x+13,506))
    for a,(name,s) in enumerate([('机身纵移',f'{dist:+.1f} mm'),('夹偏',f'{gap:.2f} mm'),
                                 ('指 1 法向力',f'{fingers[0]:.2f} N'),('指 2 法向力',f'{fingers[1]:.2f} N')]):
        y=523+39*a
        if phase not in ('open','hold') and name=='夹偏':
            s='--'
        zh(im,x+313,y,name,SOFT)
        num(d,x+594,y,s,col if a==0 else WHITE,20,True)
    zh(im,x+15,685,'开门时长',SOFT)
    num(d,x+113,685,f"{min(k,run.r['open_steps'])*.002:.3f} s",col,18)
    num(d,x+594,685,'M1  +  Piper H    /    P6',SOFT,16,True)


def canvas(n,pair,k,render):
    board=Image.new('RGB',(W,H),BG)
    draw=ImageDraw.Draw(board)
    zh(board,20,30,TITLE[n])
    zh(board,465,30,'同一抓持起点    /    拉门 60°',GOOD)
    zh(board,854,30,'慢放 25 倍' if n==93 else '原速 1×',SOFT)
    zh(board,1007,30,'开启后',SOFT)
    num(draw,1257,30,f'{k*.002:.3f} s',WHITE,23,True)
    for j,run in enumerate(pair):
        panel(board,draw,n,j,run,k,render)
    index=3 if k>=pair[0].end else 2 if k>=pair[1].r['open_steps'] else int(k>=5866)
    zh(board,20,737,NOTES[n][index])
    zh(board,20,775,FOOT93 if n==93 else FOOT,SOFT)
    return board


def generate(n,render,preview):
    runs=pair(n)
    name=f'pull{n}'
    output=HERE/(name+'.mp4')
    fps=25
    last=max(f.end for f in runs)
    ticks=list(range((-runs[0].open)%10,last,20))+[last]
    if preview:
        pos=18250
        canvas(n,runs,pos,render).save(HERE/(name+'-check.jpg'),quality=93)
        return
    if output.exists():
        raise FileExistsError(output)
    temp=HERE/(name+'.part.mp4')
    args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{W}x{H}',
          '-framerate',str(fps),'-i','-','-an','-filter_threads','1','-c:v','libx264','-threads','1',
          '-pix_fmt','yuv420p','-preset','veryfast','-crf','21','-movflags','+faststart',str(temp)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as enc:
        for i,k in enumerate(ticks):
            raw=canvas(n,runs,k,render).tobytes()
            enc.stdin.write(raw)
            if i%50==0:
                print(n,i,'/',len(ticks),flush=True)
        for _ in range(fps):
            enc.stdin.write(raw)
        enc.stdin.close()
        assert enc.wait()==0
    got=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
         'stream=width,height,duration,codec_name,nb_frames','-of','json',str(temp)]))['streams'][0]
    assert int(got['nb_frames'])==len(ticks)+fps and (got['width'],got['height'])==(W,H)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1','-i',str(temp),
                    '-filter_threads','1','-f','null','-'],check=True)
    temp.rename(output)
    stats=dict(video=got,model_sha256=model_sha,mp4_sha256=sha(output.read_bytes()),bytes=output.stat().st_size,
               clock='OPEN start, 2 ms ticks, final still for 1 second',first_tick=ticks[0],last_tick=ticks[-1],
               stride=20,matched_prefix=runs[0].r['prefix'],physics_steps_executed=0,
               records=[{k:f.r[k] for k in ('id','initial','opening','open_steps','both_steps','finger_min',
                        'door_deg','pass_strict','failure','physical_sha','trace_sha','contact_trace_sha')} for f in runs],
               missing_ticks=[f.drops for f in runs])
    (HERE/(name+'.json')).write_text(json.dumps(stats,indent=2)+'\n')
    print('verified',output,stats['bytes'],got,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['labels']:
        labels()
        raise SystemExit
    if not __debug__ or Path.cwd()!=HERE or len(os.sched_getaffinity(0))!=1 or os.sched_getscheduler(0)!=os.SCHED_IDLE:
        raise RuntimeError('use render.sh in the movie folder')
    import mujoco as mj
    assert mj.__version__=='3.3.0'
    ATLAS=Image.open(HERE/'labels.png').convert('L')
    mjb=MODEL/'B/native-models/pull.mjb'
    model_sha=sha(mjb.read_bytes())
    assert model_sha==read(MODEL/'lock.json')['models']['pull']
    model=mj.MjModel.from_binary_path(str(mjb))
    assert model.nq==32 and int(model.joint('door_single_hinge').qposadr[0])==31
    data,cam,opt=mj.MjData(model),mj.MjvCamera(),mj.MjvOption()
    model.vis.quality.offsamples=1
    opt.sitegroup[:]=0
    opt.geomgroup[3:]=0
    preview='--preview' in sys.argv[1:]
    targets=[int(a) for a in sys.argv[1:] if a!='--preview'] or [908]
    with mj.Renderer(model,height=340,width=612) as render:
        from OpenGL import GL
        print('GPU',GL.glGetString(GL.GL_RENDERER),flush=True)
        for n in targets:
            generate(n,render,preview)
