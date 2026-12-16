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
KEYS = {411:('handbase','handcombined'),93:('handbase','handcombined'),403:('mid00','mid03')}
TITLE = {411:'411 号  /  最后两度的推进',403:'403 号  /  中段停滞与恢复',93:'93 号  /  两次单指卸载'}
LABEL = {411:('原联动基线','抓深、减载与末段牵引'),93:('原联动基线','抓深、减载与末段牵引'),
         403:('未追加中段侧拉','中段按进度追加侧拉')}
PHASE = {'open':'开启','hold':'保持','release':'释放','retreat_arm':'撤臂',
         'post_release_hold':'放手后保持','stow':'收臂','retreat_base':'退车','final':'最终停车'}
NOTES = {
    411:['两侧从同一握持状态出发，沿用相同的轮腿跟踪控制。请对照门角和机身后退距离。',
         '开启后 45.02 s，右侧的末段切向修正超过 0.01 mm。两侧保持原有时间和夹偏限制。',
         '右侧已完成开启并开始保持、释放和退离。左侧仍在推进，达到目标角附近还需要满足进度判据。',
         '左侧在 55.002 s 超时，门角 59.25°。右侧在 49.360 s 完成开启，后续阶段也全部通过。'],
    403:['两侧的抓深与末段控制相同。右侧额外允许在中段低速时增加侧向牵引。',
         '约 27.95 s 开始第 16 次回正。右侧按门角和速度追加侧拉，附加参考最大 1.00 mm。',
         '左侧停在约 33°，右侧已进入保持、释放和退离阶段。两侧沿同一时钟播放。',
         '左侧在 55.002 s 超时，门角 33.18°。右侧在 51.172 s 完成开启，最终门角 59.74°。'],
    93:['原基线在 30.000 s 和 30.066 s 各出现一个 2 ms 卸载样本。右侧整个开启阶段双指持续承载。',
        '红圈标出原基线第 1 指的两个零载荷样本。图中按同一时刻对齐，此时两侧门角略有不同。']
}
FOOT = 'M1 + Piper H 仿真    /    自开启起计时    /    20 ms 姿态抽帧    /    停止后保留最后一帧    /    单起点开发对照'
FOOT93 = 'M1 + Piper H 仿真    /    载荷每 2 ms 记录    /    姿态每 20 ms 记录并保持    /    瞬时卸载以曲线为准'
SMALL = ['门角','机身纵移','指 1 法向力','指 2 法向力','夹偏','开门时长','开启超时','整程通过','最后记录位姿',
         '第 1 指','第 2 指','同一抓持起点    /    拉门 60°','6 倍速','慢放 25 倍','双指法向力','开启后','姿态时刻',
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
        stem = f'{key}-pull60-{n}-both-quiet-p6'
        self.r=r=read(ROOT/'receipts'/(stem+'.json'))
        assert r['id']==stem and r['env']==n and r['task']=='pull60' and r['applied_peak_Nm']==0
        for folder,fields,digest in [('films',['sample'],'physical_sha'),('contacts',['sample'],'contact_trace_sha'),
                                     ('snapshots',['x','door'],'trace_sha')]:
            with np.load(ROOT/folder/(stem+'.npz'),allow_pickle=False) as src:
                rows = [src[k] for k in fields]
            assert all(np.isfinite(a).all() for a in rows) and sha(b''.join(a.tobytes() for a in rows))==r[digest]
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
        self.cache=(i,wide,detail,tick,phase,angle,1000*float((p[1:3]-self.base)@self.axis),
                    float(1000*np.linalg.norm(tip-hand)),p[60:62])
        return self.cache[1:]


def pair(n):
    a,b=[Run(n,key) for key in KEYS[n]]
    assert all(a.r[k] and a.r[k]==b.r[k] for k in ('initial','opening','prefix','task','build'))
    def common(r):
        return {k:v for k,v in r['case'].items() if k not in ('group','intervention','middle')}
    assert common(a.r)==common(b.r)
    assert b.r['pass_strict'] and not b.drops
    if n==93:
        assert a.drops==[15000,15033] and a.r['pass_strict']
    else:
        assert a.r['failure']=='timeout:open' and a.r['open_steps']==27501
        assert b.r['open_steps']==(24680 if n==411 else 25586)
        assert round(a.r['door_deg'],2)==(59.25 if n==411 else 33.18)
    if n==403:
        assert a.r['case']['middle']['side']==0 and b.r['case']['middle']['side']==1.
        assert round(b.r['door_deg'],2)==59.74
    return a,b


LO,HI=14940,15090


def chart(im,d,x,run,k,j):
    c=run.c
    left=x+42
    right=x+592
    def pt(t,v):
        return round(left+(right-left)*(t-LO)/(HI-LO)),round(625-25*v)
    assert c[LO:HI+1,5:7].max()<=5.
    for y in (0,2,4):
        yy=pt(LO,y)[1]
        d.line((left,yy,right,yy),fill=LINE)
        num(d,left-8,yy,str(y),SOFT,14,True)
    for t in (LO,15000,15033,HI):
        xx=pt(t,0)[0]
        d.line((xx,499,xx,625),fill=LINE)
        num(d,xx+(-39 if t==HI else -25),644,f'{t*.002:.3f}',SOFT,14)
    for i in (0,1):
        hue=(COL[j],GOOD)[i]
        d.line([pt(t,c[t,5+i]) for t in range(LO,HI+1)],fill=hue,width=2)
    for t in run.drops:
        xx,yy=pt(t,c[t,5])
        d.ellipse((xx-6,yy-6,xx+6,yy+6),outline=RED,width=3)
    xx=pt(k,0)[0]
    d.line((xx,494,xx,629),fill=WHITE,width=1)
    for i in (0,1):
        xx,yy=pt(k,c[k,5+i])
        d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=WHITE)
    zh(im,x+16,476,'第 1 指',COL[j])
    num(d,x+92,476,f'{c[k,5]:.2f} N',RED if c[k,5]<.01 else COL[j],20)
    zh(im,x+213,476,'第 2 指',GOOD)
    num(d,x+288,476,f'{c[k,6]:.2f} N',GOOD,20)
    zh(im,x+413,476,'门角',SOFT)
    num(d,x+592,476,f'{c[k,8]:.2f}°',WHITE,20,True)
    zh(im,x+16,679,'开启阶段最低指载荷',SOFT)
    num(d,x+200,679,f"{min(run.r['finger_min']):.3f} N",RED if run.drops else GOOD,18)
    zh(im,x+338,679,'双指步数',SOFT)
    num(d,x+592,679,f"{run.r['both_steps']:,} / {run.r['open_steps']:,}",WHITE,17,True)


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
    if n==93:
        d.rounded_rectangle((x+10,126,x+230,162),6,fill=BG)
        zh(im,x+20,144,'姿态时刻',SOFT)
        num(d,x+113,144,f'{tick*.002:.3f} s',WHITE,17)
        chart(im,d,x,run,k,j)
        return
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
    zh(board,854,30,'慢放 25 倍' if n==93 else '6 倍速',SOFT)
    zh(board,1007,30,'开启后',SOFT)
    num(draw,1257,30,f'{k*.002:.3f} s',WHITE,23,True)
    for j,run in enumerate(pair):
        panel(board,draw,n,j,run,k,render)
    if n==93:
        index=int(k>=15000)
    else:
        index=3 if k>=pair[0].end else 2 if k>=pair[1].r['open_steps'] else int(k>=(22512 if n==411 else 13976))
    zh(board,20,737,NOTES[n][index])
    zh(board,20,775,FOOT93 if n==93 else FOOT,SOFT)
    return board


def generate(n,render,preview):
    runs=pair(n)
    name=f'pull{n}'
    output=HERE/(name+'.mp4')
    fps=20 if n==93 else 15
    last=max(f.end for f in runs)
    ticks=list(range(LO,HI+1)) if n==93 else list(range((-runs[0].open)%10,last,200))+[last]
    if preview:
        pos=15000 if n==93 else 28007 if n==411 else 22500
        canvas(n,runs,pos,render).save(HERE/(name+'-check.jpg'),quality=93)
        return
    if output.exists():
        raise FileExistsError(output)
    temp=HERE/(name+'.part.mp4')
    args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{W}x{H}',
          '-framerate',str(fps),'-i','-','-an','-filter_threads','1','-c:v','libx264','-threads','1',
          '-pix_fmt','yuv420p','-preset','veryfast','-crf','18','-movflags','+faststart',str(temp)]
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
               stride=1 if n==93 else 200,matched_prefix=runs[0].r['prefix'],physics_steps_executed=0,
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
    targets=[int(a) for a in sys.argv[1:] if a!='--preview'] or [411,403,93]
    with mj.Renderer(model,height=340,width=612) as render:
        from OpenGL import GL
        print('GPU',GL.glGetString(GL.GL_RENDERER),flush=True)
        for n in targets:
            generate(n,render,preview)
