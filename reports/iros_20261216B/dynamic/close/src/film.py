"""OSMesa rendering of the measured 40 prefix, active return, stationary and passive branches.
Uses only mj_fwdPosition on sampled recorded poses. No dynamics integration.
"""
import os
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',CUDA_VISIBLE_DEVICES='',
                  LIBGL_ALWAYS_SOFTWARE='1',LP_NUM_THREADS='1')
from opening import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import math,subprocess as sp
from bisect import bisect_right
green='#73EDD0';red='#FF998B';gold='#FFD488';muted='#AEC4D4';white='#EDF6FA';navy='#0D1E2D'
def record(k):
    row=read(OUT/('pull60_40_'+k+'.json'))
    p=OUT/row['array']
    assert sha(p.read_bytes())==row['array_sha']
    with np.load(p,allow_pickle=False) as z:
        return row,z['film'],z['dense'] if k!='open' else None
def scene(view,m,d,opt,cam,look,az,el,dist):
    cam.lookat[:]=look;cam.azimuth=az;cam.elevation=el;cam.distance=dist
    view.update_scene(d,camera=cam,scene_option=opt)
    for flag in (mj.mjtRndFlag.mjRND_SHADOW,mj.mjtRndFlag.mjRND_REFLECTION):
        view.scene.flags[flag]=0
    return Image.fromarray(view.render()).copy()
atlas=Image.open(P(__file__).with_name('labels.png')).getchannel('A')
@lru_cache(None)
def font(size):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',size)
@lru_cache(None)
def strip(i):
    a=atlas.crop((0,i*48,atlas.width,(i+1)*48))
    return a.crop((0,0,a.getbbox()[2],48))
def main():
    start,y,_=record('open')
    keys=['return','station','free']
    rec=[record(k) for k in keys]
    assert all(r['integration_sha']==start['integration_sha'] for r,_,_ in rec)
    assert rec[0][0]['strict'] and rec[1][0]['reason']=='grip_gap' and rec[2][0]['release_only_ok']
    cut=start['steps'];stop=cut+rec[0][0]['steps']
    z=rec[0][1];x=rec[0][2]
    assert np.array_equal(y[:,0],np.arange(0,cut,10))
    assert np.array_equal(z[:,0],np.arange(0,len(x),10))
    events=[round(r['time_s']*500) for r in start['events']]
    _,m=build(start['entry']['c'],60)
    d=mj.MjData(m)
    cam=mj.MjvCamera();opt=mj.MjvOption()
    baseline=y[np.flatnonzero(y[:,65]==1)[0],1:3].astype(float)
    axis=np.array([math.cos(start['ref_yaw']),math.sin(start['ref_yaw'])])
    ticks=list(range(0,stop,125))
    preview='--preview' in sys.argv
    if preview:ticks=[12500,cut+5500,cut+16000,cut+23500]
    dst=OUT/'pull60_cycle.mp4'
    temp=ROOT/'tmp/nominal.part.mp4'
    if not preview:
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
             '-r','20','-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','1','-crf','17',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
        enc=sp.Popen(cmd,stdin=sp.PIPE)
    with mj.Renderer(m,height=468,width=808) as view:
        scenes=[]
        for n,k in enumerate(ticks):
            j=k-cut
            if j<0:
                i=min(k//10,len(y)-1);p=y[i,1:33];phase=17+bisect_right(events,i*10)
                f=y[i,60:62];shown=i*10
            else:
                i=min(j//10,len(z)-1);p=z[i,2:34];phase=24+int(z[i,1]);f=x[i*10,5:7];shown=cut+i*10
            d.qpos[:]=p;mj.mj_fwdPosition(m,d)
            tip=d.site('p4_grasp').xpos.copy()
            angle=math.degrees(p[-1])
            body=1000*(p[:2]-baseline)@axis
            frame=Image.new('RGB',(1280,720),navy)
            panel=ImageDraw.Draw(frame)
            def title(a,u,v,col=white):
                b=strip(a);frame.paste(col,(u,v-24,u+b.width,v+24),b)
            def label(txt,u,v,size=18,color=white):
                panel.text((u,v),txt,font=font(size),fill=color,anchor='lm')
            title(0,24,36);title(1,836,35,muted)
            wide=scene(view,m,d,opt,cam,[.77,.16,.52],-23,-21,2.64)
            tight=scene(view,m,d,opt,cam,tip,54+.72*angle,-28,.47).resize((400,232),Image.Resampling.LANCZOS)
            frame.paste(wide,(24,74));frame.paste(tight,(854,74))
            panel.rounded_rectangle((34,84,183,122),6,fill=navy)
            title(phase,48,103,green)
            panel.rounded_rectangle((865,84,985,119),5,fill=navy)
            title(9,878,102)
            title(10,858,336);title(45,858,531,muted)
            for deg in (0,30,60):
                yv=469-1.55*deg
                panel.line((905,yv,1243,yv),fill='#365366',width=1)
                label('%2d°'%deg,858,yv,15,muted)
            for sec in (0,15,30,45,60):
                label(str(sec)+'s',897+sec*5.43,491,14,muted)
            for order,((r,_,a),col) in enumerate(zip(rec,[green,red,gold])):
                if j>=0:
                    e=min(j,len(a)-1)
                    ix=np.unique(np.r_[np.arange(0,e,51),e])
                    pts=[(905+v*.002*5.63,469-1.55*a[v,1]) for v in ix]
                    if len(pts)>1:panel.line(pts,fill=col,width=3 if order==0 else 2)
                    u,v=pts[-1]
                    panel.ellipse((u-4,v-4,u+4,v+4),fill=col)
                yrow=561+order*33
                title(11+order,858,yrow,col)
                value=(r['end_deg'] if j>=len(a) else a[e,1]) if j>=0 else None
                label('  --' if j<0 else ('%7.3f°'%value),970,yrow,19,col)
                if j>=len(a):title(14+order,1113,yrow,col)
            title(2,25,573,muted);title(3,192,573,muted);title(4,482,573,muted);title(32,686,573,muted)
            label('%6.2f°'%angle,22,610,28,green)
            label('%5.2f / %5.2f N'%tuple(f),182,609,23)
            label('%+6.1f mm'%body,473,609,23)
            label('%5.1f s'%(shown*.002),680,609,23)
            panel.line((24,645,1254,645),fill='#365366',width=3)
            panel.line((24,645,24+1230*shown/stop,645),fill=green,width=3)
            ix=24+1230*cut/stop
            panel.line((ix,637,ix,653),fill=gold,width=3)
            title(36 if j<0 else 37 if j<16380 else 38 if j<22500 else 39,24,681)
            if j>17367:title(49,853,682,muted);label('%+.2f mm'%rec[0][0]['body_mm'],1030,681,22,green)
            else:title(40,785,681,muted)
            if preview:scenes.append(frame)
            else:
                enc.stdin.write(frame.tobytes())
                if n%50==0:print(n,len(ticks),flush=True)
        if preview:
            out=Image.new('RGB',(1600,900))
            for i,scene_i in enumerate(scenes):out.paste(scene_i.resize((800,450)),(i%2*800,i//2*450))
            out.save(ROOT/'tmp/preview.jpg',quality=93)
            return
        enc.stdin.close();assert enc.wait()==0
    assert temp.stat().st_size<20_000_000
    temp.replace(dst)
    put(OUT/'pull60_cycle.json',dict(file=dst.name,sha256=sha(dst.read_bytes()),n_frames=len(ticks),
        hz=20,playback=5,first=0,last_tick=ticks[-1],stride=125,physical_steps=stop,cut=cut,
        note='At each 5x tick use the last measured 50 Hz pose at or before that tick. Angles in the plot are measured at 500 Hz. Curves stop at each actual terminal sample.',
        sources={k:r['array_sha'] for k,r in zip(['open',*keys],[start,*[r for r,_,_ in rec]])}))
if __name__=='__main__':main()
