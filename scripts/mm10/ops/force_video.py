"""Replay synchronized solved native state arrays, without stepping the simulator."""
from scripts.mm10.runtime10 import *
from scripts.mm09 import native as n,common as c
from scripts.mm10.daily import OUT
from PIL import Image,ImageDraw,ImageFont
import numpy as np,mujoco as mj,torch
def export():
    i=69;d=OUT/'force-0069';d.mkdir(exist_ok=True,parents=True)
    keys=[f'force-{a}-{i:03}' for a in range(3)]
    info=[row(k) for k in keys];assert len({a['draw'] for a in info})==1
    motions=[np.load(locked(k,'motion.npz')) for k in keys]
    q=[m['qpos'] for m in motions];vel=[m['qvel'] for m in motions];waves=[m['wave'] for m in motions]
    assert all(np.array_equal(x[0],q[0][0]) for x in q)
    for k in keys:
        for suffix in ['motion.npz','force.npz']:
            src=locked(k,suffix);dst=d/(k+'-'+suffix)
            if not dst.exists():
                with atomic(dst) as f,src.open('rb') as stream:shutil.copyfileobj(stream,f)
            assert sha(src)==sha(dst)
    w=n.World(OLD9,c.draws('engineering')[i]);renderer=mj.Renderer(w.m,height=310,width=456)
    camera=mj.MjvCamera();mj.mjv_defaultCamera(camera);camera.type=mj.mjtCamera.mjCAMERA_FREE
    w.d.qpos[:]=q[0][0];mj.mj_forward(w.m,w.d)
    camera.lookat[:]=w.d.site_xpos[w.j.handle];camera.distance=1.00
    b=w.m.body('m1_base_link').id;vec=camera.lookat-w.d.xpos[b]
    camera.azimuth=np.rad2deg(np.arctan2(vec[1],vec[0]))+36;camera.elevation=-18
    opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
    bg='#0e1a27';W=1440;H=680
    big=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',25)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    names=['Original 20 ms target','6-joint interpolation','Fixed target (diagnostic)']
    colors=['#ff957d','#79e8c9','#9fbbdf']
    dest=d/'MM10-0069.mp4';tmp=d/'.movie.mp4'
    proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-an','-vcodec','libx264','-threads','1','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    try:
        frames=0
        for t in range(0,max(len(z) for z in q),2):
            im=Image.new('RGB',(W,H),bg);paint=ImageDraw.Draw(im)
            paint.text((24,12),'MM10   /   Pull 25 degrees    0069',font=big,fill='white')
            paint.text((990,18),f'Shared pre-grasp state     +{t*.02:4.2f} s',font=font,fill='#d1dde6')
            for k in range(3):
                x=20+472*k;frame=min(t,len(q[k])-1);finished=t>=len(q[k])-1
                w.d.qpos[:]=q[k][frame];w.d.qvel[:]=vel[k][frame];mj.mj_forward(w.m,w.d)
                renderer.update_scene(w.d,camera=camera,scene_option=opt)
                im.paste(Image.fromarray(renderer.render()),(x,98))
                paint.text((x,60),names[k],font=big,fill=colors[k])
                stop=min(max(1,t*10),len(waves[k]));trace=waves[k][:stop];peak=max(trace[:,0]);a=trace[-1,3]
                paint.text((x,421),f'Door {a:5.2f} deg     Peak {peak:4.2f} N',font=font,fill='white')
                paint.text((x,449),'Stopped by original judge' if finished and info[k]['failure'] else ('End of window' if finished else 'Native replay'),font=small,fill=colors[k])
                y0=605
                for y0v in (0,3,6):
                    yy=y0-y0v*19
                    paint.line((x,yy,x+448,yy),fill='#844c49' if y0v==6 else '#304353',width=1)
                curve=[(x+j*448/3000,y0-min(6.7,float(val))*19) for j,val in enumerate(trace[:,0])]
                if len(curve)>1:paint.line(curve,fill=colors[k],width=1)
                paint.text((x,610),'0 s                     Net door force                     6 s',font=small,fill='#c2d0dd')
            paint.text((20,647),'2 ms solved loads   /   20 ms commands   /   red line 6 N   /   each view freezes at its own terminal state',font=font,fill='#c2d0dd')
            proc.stdin.write(im.tobytes());frames+=1
            if t==100:im.save(d/'comparison.png')
    finally:
        proc.stdin.close();status=proc.wait();renderer.close();w.close()
    assert status==0
    check=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(tmp)]))
    assert len(check['streams'])==1 and int(check['streams'][0]['nb_read_frames'])==frames
    tmp.replace(dest)
    write(d/'manifest.json',dict(frames=frames,audio=False,sha256=sha(dest),source_ids=[a['id'] for a in info],rate=25,
        native_steps=0,origin='same s03, displayed wall time relative to common snapshot',
        substep_columns='count, substep_0based, judge_before, servo[23], bias[23], q[6], qvel[6], force[23], door_q, door_v, ncon, nefc, iterations, last_gradient, last_improvement, warnings, raw[6], delta[6], err[6], raw_deg, effective_deg, ik_m, ik_rad, cumulative_contacts',
        pairs='geom1, geom2, fn, ft1, ft2',wave='net_door_N, tcp_m, station_m, angle_deg, both, continuous_ready_s, finger_N[2]'))
    print(dest,frames,sha(dest),dest.stat().st_size)
if __name__=='__main__':export()
