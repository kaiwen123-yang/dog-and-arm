"""Silent, identity-linked 25 fps reconstruction from actual 50 Hz joint states."""
from scripts.mm08.io8 import *
import subprocess,sys
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw,ImageFont
from scripts.multimodal.obs_native import World
from learning.multimodal.judge import PHASES
def render(name):
    folder=R/"cases"/name
    spec=read(folder/"spec.json");res=read(folder/"result.json")
    dest=R/"videos";dest.mkdir(exist_ok=True)
    out=dest/(name+".mp4");temp=out.with_suffix(".pending.mp4")
    if out.exists() and out.with_suffix(".json").exists():return
    if "stage" in spec:
        from scripts.mm08.physical import source
        draw,_=source(spec)
    else:draw=read(R/"splits"/(spec["split"]+".json"))[spec["i"]]
    world=World(R,draw);model=world.m;data=world.d
    with np.load(folder/"motion.npz") as a:q=a["qpos"];v=a["qvel"];t=a["t"]
    traces=np.load(folder/"trace.npy")
    assert len(q)==len(traces)+1
    renderer=mj.Renderer(model,height=360,width=480)
    opt=mj.MjvOption();opt.sitegroup[:]=0;opt.geomgroup[3:]=0
    cmd=["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x448","-r","25","-i","-","-an","-vcodec","libx264","-threads","1","-crf","21","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    bold=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",17)
    n=0
    try:
        for i in range(0,len(q),2):
            data.qpos[:]=q[i];data.qvel[:]=v[i];mj.mj_forward(model,data)
            img=Image.new("RGB",(960,448),(13,25,39))
            for j,camera in enumerate(("p6_overview","wrist_rgbd")):
                renderer.update_scene(data,camera=camera,scene_option=opt)
                img.paste(Image.fromarray(renderer.render()),(480*j,32))
            tr=traces[min(i,len(traces)-1)];phase=PHASES[int(tr[1])]
            text=ImageDraw.Draw(img)
            text.text((12,5),f"MM08   /   {name}     {res['task']}    |    {t[i]:.2f} s     {phase}",font=bold,fill="#f2f7fe")
            text.text((737,7),"WRIST   /   RECONSTRUCTION",font=font,fill="#75e7cf")
            text.text((12,398),f"Judge {int(tr[1])}/12     Shadow {int(tr[2])}     Axial {1000*tr[5]:+.1f} mm     Jaw {1000*tr[-3]:.1f} mm     Door {tr[-2]:.2f} N",font=font,fill="white")
            text.text((12,422),f"Native 3.3.0    |    inherited {res['inherited']}    |    {'A1702 / u524288 navigation + P6-v2' if name.startswith('hybrid') else 'training snapshot / applied DART replay'}    |    final {res['events']}/12",font=font,fill="#83d8ee")
            proc.stdin.write(img.tobytes());n+=1
    finally:
        proc.stdin.close();status=proc.wait();renderer.close();world.close()
    assert status==0
    count=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries","stream=nb_read_frames","-of","csv=p=0",str(temp)]))
    assert count==n and n>0
    temp.replace(out)
    write(out.with_suffix(".json"),dict(case=name,draw=draw["id"],result_sha256=sha(folder/"result.json"),trajectory_sha256=sha(folder/"motion.npz"),actor=res["actor_sha"],sha256=sha(out),frames=n,fps=25,source="saved qpos/qvel reconstruction, no synthetic actions, no audio",first_failure=res["first_failure"],phase_count=res["events"],inherited=res["inherited"]))
    print(name,n,sha(out),flush=True)
if __name__=="__main__":
    for name in sys.argv[1:]:render(name)

