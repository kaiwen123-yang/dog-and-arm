"""Silent 25 fps replay of solved states and synchronized 500 Hz loads."""
from scripts.mm09.common import *
import numpy as np,mujoco as mj
from PIL import Image,ImageDraw,ImageFont
from scripts.multimodal.obs_native import World
from learning.multimodal.judge import PHASES
def render(j,d,cost):
    name=j['source'];res=result(name);src=locked(name,'motion.npz')
    draw=read(OLD/'splits/dev.json')[res['i']] if res['mode']=='old' else draws(res['split'])[res['i']]
    assert res['draw']==draw['id']
    with np.load(src) as a:
        q,v,t,trace,force=[a[k] for k in ('qpos','qvel','t','trace','force')]
    assert len(q)==len(trace)+1 and len(force)==res['substeps']
    w=World(R,draw);m=w.m;data=w.d
    renderer=mj.Renderer(m,height=300,width=400)
    opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
    temp=d/'.movie.mp4';out=d/'movie.mp4'
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x404','-r','25','-i','-','-an','-vcodec','libx264','-threads','1','-crf','23','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    n=0
    try:
        for i in range(0,len(q),2):
            data.qpos[:]=q[i];data.qvel[:]=v[i];mj.mj_forward(m,data)
            img=Image.new('RGB',(800,404),(13,25,39))
            for k,cam in enumerate(('p6_overview','wrist_rgbd')):
                renderer.update_scene(data,camera=cam,scene_option=opt)
                img.paste(Image.fromarray(renderer.render()),(400*k,30))
            a=trace[min(i,len(trace)-1)];phase=PHASES[int(a[1])]
            f=force[min(i*10,len(force)-1):i*10+20]
            text=ImageDraw.Draw(img)
            text.text((10,5),f"MM09   {name[:58]}  {res['task']}  |  t={t[i]:.2f}s   {phase}",font=font,fill='white')
            text.text((10,335),f"Events {int(a[1])}/12   inherited {res['inherited']}   TCP {f[:,1].min()*1000:.1f} mm   Jaw {f[0,2]*1000:.1f} mm   Peak {f[:,3].max():.2f} N   margin {a[42]:.3f} rad",font=font,fill='#81e8db')
            text.text((10,356),f"vx/wz {a[18]:+.3f} {a[19]:+.3f}    J1 target / encoder {a[45]:+.3f} / {a[32]:+.3f} rad     {res['draw']}   |   2 ms",font=font,fill='white')
            text.text((10,378),f"Native 3.3.0   {res['mode']}  {res['intervention']}    {res['failure'] or 'end of trace'}     source {res['files']['motion.npz'][:12]}",font=font,fill='#90bfef')
            proc.stdin.write(img.tobytes());n+=1
            if n%100==0:emit(d/'progress.json',frames=n)
    finally:
        proc.stdin.close();status=proc.wait();renderer.close();w.close()
    assert status==0
    count=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(temp)]))
    assert n==count and n>0
    temp.replace(out)
    with atomic(d/'loads.npz') as f:np.savez_compressed(f,wave=force)
    return dict(source=name,draw=res['draw'],reason=j.get('reason'),trajectory_sha=sha(src),result_sha=sha(dst(name)/'result.json'),
                frames=n,fps=25,decoded=count,actor_sha=res['actor_sha'],failure=res['failure'],event_log=res['event_log'],
                wave_columns=['phase','tcp_m','jaw_m','net_N','left_N','right_N','xy_m','yaw_deg'],audio=False)
