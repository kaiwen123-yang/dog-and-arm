"""Reproduce MM08 evidence sheets. Run from the repository root on Linux."""
from pathlib import Path
import subprocess, json, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor
P=Path('results/multimodal/mm08_20261210')
D=Path('results/planning/mm09_20261210/frames')
D.mkdir(exist_ok=True,parents=True)
def work(mp4):
    name=mp4.stem
    v=json.loads(mp4.with_suffix('.json').read_text())
    src=P/'examples'/name
    for path,key in [(mp4,'sha256'),(src/'result.json','result_sha256'),(src/'motion.npz','trajectory_sha256')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==v[key]
    rec=json.loads((src/'result.json').read_text())
    tr=np.load(src/'trace.npy',allow_pickle=False)
    grip=np.load(src/'grip-2ms.npy',allow_pickle=False)
    t=np.load(src/'motion.npz',allow_pickle=False)['t']
    assert len(tr)+1==len(t) and v["frames"]==len(range(0,len(t),2))
    n=v["frames"]
    if name.startswith('hybrid'):
        events=rec['event_log']
        times=[x['time_s']for x in events]
        picks=[0,2,7,times[1],times[1]+1,times[1]+3,times[1]+5,times[2]-.65,times[2],times[3],.5*(times[3]+times[4]),times[4],times[5],times[6],times[7],times[9],times[10],times[11]]
    else:picks=np.linspace(t[0],t[-1],8)
    idx=sorted({int(np.argmin(abs(t[::2]-p)))for p in picks})
    sel='+'.join('eq(n\\,%d)'%i for i in idx)
    raw=subprocess.check_output(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(mp4),'-vf',f'select={sel},scale=640:298','-fps_mode','passthrough','-f','rawvideo','-threads','1','-pix_fmt','rgb24','-'])
    assert len(raw)==len(idx)*640*298*3
    sheet=Image.frombytes('RGB',(640,298*len(idx)),raw)
    grid=Image.new('RGB',(1280,298*((len(idx)+1)//2)),'white')
    for j in range(len(idx)):grid.paste(sheet.crop((0,298*j,640,298*(j+1))),((j%2)*640,(j//2)*298))
    grid.save(D/f'{name}.jpg',quality=88)
    details=dict(case=name,sha256=v["sha256"],frames=n,inspected_frames=idx,peak_all_N=rec['peak_force_N'],grip_first_ms=(2*(grip[:,0]-grip[0,0])).tolist(),grip_force_N=grip[:,-2].tolist(),
        events=[(x['phase'],x['time_s'],x['hinge_deg'])for x in rec['event_log']])
    if name.startswith('hybrid'):
        start=np.flatnonzero(tr[:,1]==2)[0]
        op=tr[(tr[:,1]>=2)&(tr[:,1]<10)]
        details.update(operation_steps=len(op),nonzero_teacher_base_rows=int(np.any(abs(op[:,9:11])>1e-10,axis=1).sum()),sampled_after_settle=[
            dict(delta_s=i*.02,tcp_mm=float(1000*np.linalg.norm(tr[start+i,3:6])),jaw_mm=float(1000*tr[start+i,-3]),
                 command_delta=float(abs(tr[start+i,11:17]-tr[start,11:17]).max())) for i in (0,1,16,25,50,100,150,250,350,400)])
    return details
with ThreadPoolExecutor(3) as ex:
    rows=list(ex.map(work,sorted((P/'videos').glob('*.mp4'))))
(D/'index.json').write_text(json.dumps(rows,indent=2)+'\n')
print([(x['case'],x['frames'],len(x['inspected_frames']))for x in rows])
