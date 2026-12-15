"""Normal speed video of measured poses, from frame zero. CPU render only."""
import os,sys,math,subprocess
from pathlib import Path as P
from PIL import Image,ImageFont,ImageDraw
texts=['93 号高阻拉门   /   全程仿真记录','驶近','停稳','预抓取','接近把手','抓稳把手','拉门','保持','释放','撤臂','放手后保持','收臂','退车','停车','门角','夹偏','门净力','机身纵向位移','初始位姿','开启时取零','双指接触','实测姿态   /   原速','已通过全部 13 个阶段','阶段','握持后主动退车','调整腕姿和牵引量','机身开始退离','已主动释放','轮地支撑','准备接触','控制回放   /   无训练','开门后段','目标','仿真时间','夹爪实际开度','力反馈与握持回正','保持后放手']
if sys.argv[1]=='labels':
    img=Image.new('L',(700,40*len(texts)))
    f=ImageFont.truetype(sys.argv[2],21)
    for i,t in enumerate(texts):
        ImageDraw.Draw(img).text((0,i*40+20),t,anchor='lm',fill=255,font=f)
    img.save('full93-text.png');raise SystemExit
import pull90_video as v
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import hashlib
INK='#092031';PANEL='#113146';MINT='#51E4C2';SILVER='#AFC7D4'
label=Image.open(P(__file__).with_name('full93-text.png')).convert('L')
def put(b,j,x,y,c='white'):
    m=label.crop((0,40*j,700,40*j+40))
    m=m.crop((0,0,m.getbbox()[2],40))
    b.paste(c,(x,y-20,x+m.width,y+20),m)
def init():
    global sim,m,d,view,opt,camera,film
    import mujoco as mj
    sim=mj
    film=v.Film(sys.argv[1],'')
    assert film.r['pass_strict'] and len(film.r['events'])==13
    path=v.MODEL_ROOT/'B/native-models/pull.mjb'
    assert v.digest(path.read_bytes())==v.read(v.MODEL_ROOT/'lock.json')['models']['pull']
    m=mj.MjModel.from_binary_path(str(path));d=mj.MjData(m)
    m.vis.quality.offsamples=1
    opt=mj.MjvOption()
    opt.sitegroup[:]=0;opt.geomgroup[3:]=0
    view=mj.Renderer(m,height=504,width=896);camera=mj.MjvCamera()
    camera.lookat[:]=[.89,.15,.57]
    camera.distance=2.63;camera.elevation=-22;camera.azimuth=-46
def frame(j):
    y=film.y[j]; t=y[0]/500.
    d.qpos[:]=y[1:33];sim.mj_fwdPosition(m,d)
    view.update_scene(d,camera=camera,scene_option=opt)
    for k in (sim.mjtRndFlag.mjRND_SHADOW,sim.mjtRndFlag.mjRND_REFLECTION):view.scene.flags[k]=0
    pic=Image.fromarray(view.render())
    b=Image.new('RGB',(1200,648),INK);draw=ImageDraw.Draw(b)
    b.paste(pic,(10,74))
    def code(x,y,t,size=20,c='white'):v.text(draw,x,y,t,size,c,True,True)
    i=min(13,1+v.bisect_right(film.ends,int(y[0])))
    put(b,0,18,36);code(425,36,'M1 + PIPER H     /     1x',20,SILVER)
    code(775,36,'%05.2f / %.2f s'%(t,film.r['steps']*.002),20)
    code(1014,36,'%02d / 13'%i,20,MINT);put(b,i,1116,36,MINT)
    draw.rounded_rectangle((916,74,1190,577),10,fill=PANEL)
    D=np.rad2deg(y[32])
    put(b,14,936,112,SILVER);code(935,162,'%5.2f°'%D,41,MINT)
    draw.rectangle((936,205,1171,212),fill='#375262')
    draw.rectangle((936,205,936+int(np.clip(D/60,0.,1.)*235),212),fill=MINT)
    put(b,17,936,248,SILVER)
    dist=1000*float((y[1:3]-film.base)@film.axis)
    if j<film.zero:put(b,19,936,288)
    else:code(935,288,'%+.1f mm'%dist,29)
    put(b,15,936,342,SILVER)
    gap=np.linalg.norm(d.site('p4_grasp').xpos-d.site('door_single_front_handle').xpos)*1e3
    if i in (6,7):code(935,384,'%.3f mm'%gap,29)
    else:code(935,384,'--',26)
    put(b,16,936,436,SILVER);code(935,475,'%.2f N'%np.linalg.norm(y[62:65]),29)
    put(b,28,936,537,SILVER);code(1112,537,'%d/4'%np.count_nonzero(y[56:60]>=1.),20)
    if i==6:
        draw.rounded_rectangle((28,88,317,133),6,fill=INK)
        put(b,34,44,110,SILVER);code(184,110,'%.2f mm'%(1000*(y[30]-y[31])),18,MINT)
    for idx in range(13):draw.rectangle((10+idx*91,588,96+idx*91,593),fill=MINT if idx<i else '#35505F')
    put(b,21,18,619,SILVER)
    put(b,29 if i<6 else (35 if j-film.zero<1250 else 25) if i==6 else 36 if i<=8 else 27 if i<=11 else 26,518,619)
    code(1015,620,'MuJoCo 3.3.0',18,SILVER)
    return b
def segment(idx):
    p=P('tmp')/('part%02d.mp4'%idx)
    js=list(range(0,len(film.y),4))
    a=len(js)*idx//8;b=len(js)*(idx+1)//8
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x648','-r','25/2','-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','19','-pix_fmt','yuv420p',str(p)],stdin=subprocess.PIPE) as enc:
        for j in js[a:b]:
            im=frame(j)
            if j==1200:im.save('full93.png')
            enc.stdin.write(im.tobytes())
        enc.stdin.close();assert enc.wait()==0
    return idx,len(js[a:b])
if __name__=='__main__':
    if '--preview' in sys.argv:
        init();frame(1200).save('full93.png');view.close()
    else:
        with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
            for r in pool.map(segment,range(8)):print(r,flush=True)
        P('tmp/sequence.txt').write_text(''.join("file 'part%02d.mp4'\n"%k for k in range(8)))
        subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','0','-i','tmp/sequence.txt','-c','copy','-movflags','+faststart','full93.mp4'],check=True)
        print('complete',flush=True)


