"""D006 matched full-start replay. Feed pair='job:left|job:right' in movie5's
segment/assembly spec. For an earlier comparator use 'D005:job:method' on the left.
No pose interpolation, policy call, renderer-based sensor or physics step.
"""
import os
import re
import sys
from pathlib import Path
from PIL import Image,ImageDraw
import movie5 as base
from movie5 import sha,read,np,Track,W,H,FPS,text,WHITE,INK,GREY,MINT,GOLD,PANEL

G=Path(os.environ['G'])
OLD=Path(os.environ['F'])
ORIGINAL=base.dashboard
CAMERA=base.Cameras


def track(label,left):
    older=label.startswith('D005:')
    root=OLD if older else G
    assert left or not older
    job,method=label.removeprefix('D005:').removeprefix('D006:').split(':')
    assert all(re.fullmatch('[a-zA-Z0-9_-]+',a) for a in (job,method))
    h=root/'jobs'/job
    issue=read(h/'issued.json')
    receipt=read(root/'receipts'/(job+'.json'))
    assert receipt['issued_sha']==sha(h/'issued.json') and receipt['result_sha']==sha(h/'result.json')
    book=read(h/'result.json')
    assert issue['spec_sha']==book['spec_sha']==sha(h/'spec.json')
    info=book['meta']
    assert info==read(h/'native_plan.json') and info['decision']==sha(root/'src/decision.json')
    assert book['mode']=='full'
    row=next(r for r in book['rows'] if r['id']==method)
    assert row['from_zero'] and not row['origin'] and not row['truncated']
    assert row['root']==info['root'] and row['task']==info['task']
    assert row['hidden_invariance']==row['decisions']
    # baseline=False retains the recorded posture on both sides.
    title=('D005' if older else 'D006')+'    '+method.replace('_',' ')
    t=Track(h/method,title,info['scene'],False)
    assert t.r==row
    t.color=base.BLUE if left else MINT
    with np.load(h/method/'trace.npz',allow_pickle=False) as data:
        t.roll=np.zeros(len(t.u)) if older else data['roll']
        assert len(t.roll)==len(t.u) and np.isfinite(t.roll).all()
        assert np.array_equal(data['sensor'][1:,52:75],data['low'][:-1,46:])
        assert np.array_equal(data['low'][:,30:46].clip(-1.,1.).astype('f'),data['low'][:,46:62])
    t.meta.update(source=label,controller=row['cfg'],clean_full=bool(row['full'] and not row['early']))
    return info,t


def pair(name):
    a,b=name.split('|')
    assert a!=b
    m,left=track(a,True)
    n,right=track(b,False)
    for k in ('root','task','scene','load','friction','damping','params','arm','scale','phase'):
        assert m[k]==n[k],k
    assert np.array_equal(left.q[0],right.q[0]) and np.array_equal(left.v[0],right.v[0])
    side=m['scene']['side']
    model=G.parent/'mm09-20261210/B/native-models'/(side+'.mjb')
    assert sha(model)==base.MODELS[side]
    end=max(left.n,right.n)
    times=list(range(0,end,500//FPS))+[end]
    desc=dict(pair=name,source=m['source'],root=m['root'],task=m['task'],
              friction_Nm=m['friction'],damping=m['damping'],model_sha=base.MODELS[side],
              left=left.meta,right=right.meta,fps=FPS,width=W,height=H,speed=1,
              frames=len(times),duration_s=end/500,encoded_duration_s=len(times)/FPS,
              renderer_sha=sha(Path(base.__file__)),script_sha=sha(Path(__file__)),
              sampling='Recorded state every 40 ms from zero plus the final solved state. Freeze at the last stored pose. No interpolated success or extra physics. Force from the last completed 2 ms interval, commands from the preceding control interval.')
    base.Cameras=Push if side=='push' else CAMERA
    return (left,right),model,times,desc


class Push(CAMERA):
    def view(self,renderer,center,angle,height,distance):
        if renderer is self.wide:
            return super().view(renderer,[1.65,.04,.67],148.,-22.,2.54)
        return super().view(renderer,center,133.,-22.,.49)


def dashboard(image,d,x,t,views,clock):
    ORIGINAL(image,d,x,t,views,clock)
    step,i,_=t.sample(clock)
    d.rectangle((x+1,745,x+base.VW-2,807),fill=PANEL)
    text(d,x+17,753,'BODY COMMANDS',14,t.color,True)
    if step:
        vx,wz=t.u[i-1,:2]*1000
        h,p=t.posture[i-1]*1000
        r=t.roll[i-1]*1000
        s=f'v {vx:+.1f} mm/s     yaw {wz:+.1f} mrad/s     z {h:+.1f} mm     pitch {p:+.1f} mrad     roll {r:+.1f} mrad'
    else:
        s='Initial state'
    text(d,x+17,778,s,17,WHITE,limit=base.VW-34)


def compose(tracks,frames,clock,end,meta):
    image=Image.new('RGB',(W,H),INK)
    d=ImageDraw.Draw(image)
    t=tracks[0]
    text(d,26,15,'D006    /    M1 + Piper H',29,WHITE,True)
    text(d,27,54,'MUJOCO SIMULATION     ·     FRAME-ZERO REPLAY',15,MINT,True)
    text(d,565,17,f"{t.scene['side'].title()} {t.scene['goal']}°     ·     Hinge friction   {meta['friction_Nm']:.3f} N·m",23,WHITE,True)
    text(d,566,54,'Matched initial state, door and task limits',17,GREY)
    text(d,1574,17,f'1×     {clock/500:.3f} / {end/500:.3f} s',26,WHITE,True,True)
    text(d,1574,54,'25 fps     ·     500 Hz measurement log',17,GREY,False,True)
    for x,t,views in zip((24,812),tracks,frames):
        dashboard(image,d,x,t,views,clock)
    d.rectangle((24,824,1575,830),fill=base.LINE)
    d.rectangle((24,824,24+int(1551*clock/end),830),fill=MINT)
    text(d,25,851,'Open and hold limits    ·    TCP gap 5 mm    /    Net force 6 N',19,GREY)
    early=[(k,t.early_ms) for k,t in zip(('Left','Right'),tracks) if t.early]
    if early:
        note='Permission before E2    ·    '+'    /    '.join(f'{k}   {v} ms' for k,v in early)
    else:
        note='No premature arm authorization'
    text(d,1574,851,note,19,GOLD if early else GREY,True,True,820)
    return image


if __name__=='__main__':
    base.J=G/'jobs'
    base.F=G
    base.pair=pair
    base.compose=compose
    base.main(sys.argv[1],Path(sys.argv[2]))
