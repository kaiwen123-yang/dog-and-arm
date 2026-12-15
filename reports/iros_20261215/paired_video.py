"""Offline rendering only, using recorded poses. No policy or dynamics calls."""
from pathlib import Path as P
import numpy as np, mujoco as mj,hashlib,json,subprocess,sys,math
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
root=P('/root/autodl-tmp/mm09-20261210')
def read(p):return json.loads(P(p).read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
@lru_cache(None)
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',n)
def put(d,xy,t,n,color='#D8E5EE'):d.text(xy,t,font=font(n),fill=color)
def video(task,preview=False):
    side=task[:4]
    mpath=root/('B/native-models/'+side+'.mjb')
    assert digest(mpath.read_bytes())==read(root/'lock.json')['models'][side]
    m=mj.MjModel.from_binary_path(str(mpath));data=mj.MjData(m)
    m.vis.quality.offsamples=1
    cam=mj.MjvCamera()
    cam.lookat[:]=[1.02,.13,.53] if side=='pull' else [1.72,.1,.54]
    cam.azimuth=-32 if side=='pull' else 124
    cam.elevation=-21
    cam.distance=2.75
    opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
    streams=[]
    for group in ['park','move']:
        k=group+'-'+task+'-40-nominal-quiet-p6'
        r=read('receipts/'+k+'.json')
        with np.load('films/'+k+'.npz') as z:y=z['sample']
        assert digest(y.tobytes())==r['physical_sha'] and r['pass_strict']
        h=y[y[:,65]>0]
        streams.append((r,h))
    assert streams[0][0]['prefix']==streams[1][0]['prefix']
    n=min(len(y) for _,y in streams)
    fps=15;step=10
    ids=[n//2] if preview else list(range(0,n,step))+[n-1]*15
    if not preview:
        out=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1200x574','-framerate',str(fps),'-i','-','-c:v','libx264','-preset','veryfast','-threads','1','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',task+'.mp4'],stdin=subprocess.PIPE)
    with mj.Renderer(m,height=334,width=588) as view:
        for i in ids:
            board=Image.new('RGB',(1200,574),'#0E1D29')
            d=ImageDraw.Draw(board)
            put(d,(19,10),'M1  /  PIPER H      '+task.upper()+' deg    |    OPEN PHASE    |    3x    |    t = %05.2f s'%(i*.02),21)
            for j,(r,h) in enumerate(streams):
                u=6+j*600;c=['#B9C8D6','#5CE2BE'][j]
                p=h[i]
                data.qpos[:]=p[1:33]
                mj.mj_fwdPosition(m,data)
                view.update_scene(data,camera=cam,scene_option=opt)
                view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                view.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
                board.paste(Image.fromarray(view.render()),(u,78))
                put(d,(u+12,46),['A    Parked + arm','B    Rolling + posture + arm'][j],20,c)
                b=1000*np.linalg.norm(p[1:3]-h[0,1:3])
                q=np.rad2deg(np.max(abs(p[24:30]-h[0,24:30])))
                put(d,(u+10,419),'Base XY  %5.1f mm   |  Door %5.1f deg'%(b,np.rad2deg(p[32])),19,c)
                put(d,(u+10,452),'Max arm joint change  %5.1f deg   |  Grip %s'%(q,'BOTH' if p[68] else 'LOST'),16)
                d.rectangle((u+11,488,u+571,497),fill='#334955')
                d.rectangle((u+11,488,u+11+min(560,b*8),497),fill=c)
                put(d,(u+11,502),'Horizontal base displacement from first open sample, 0-70 mm',14)
            put(d,(18,540),'Recorded P6 simulation  /  20 ms pose samples  /  0.2 s between frames  /  Same initial state  /  No training',16,'#9DAEBB')
            if preview:board.save(task+'.png')
            else:out.stdin.write(board.tobytes())
    if not preview:out.stdin.close();assert out.wait()==0
if __name__=='__main__':video(sys.argv[1],len(sys.argv)>2)
