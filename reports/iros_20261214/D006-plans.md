# D006 的历史计划生成源码

下列内容保留生成开发计划时的变量、继承关系和消融定义。仅供阅读。历史运行以已签发的 plans JSON 和运行分支上的控制源码为准。原本地提交器、会话身份和服务器管理脚本不在这里执行。

## align.py

源文件 SHA-256 为 `f1ad358b072a9ac3c5a98a8b768571e24d839c22bbfa5c855e4a31de00e962fb`。

```python
from load_plan import *
def setting(name,**kw):
 cfg=dict(pre_v=.008,pre_end=-44)
 cfg.update(kw);return entry(name,**cfg)
def unit(i,items,p=None,workers=1,**kw):
 s=run(i,items,p,workers,**kw);s['worker']='align_run.py';return s
def publish(name,tasks,note,addons=()):
 wave6(name,tasks,note,['align6.py','load6.py',*addons])
if __name__=='__main__':
 variants=[setting(f'v{abs(j)}',pre_end=j) for j in (-62,-48,-36,-25)]
 variants+=[setting('pitch',pre_z=-.0016,pre_pitch=.0023,pre_end=-30),setting('up',pre_z=.002,pre_pitch=-.0025,pre_end=-32)]
 tasks={'trim06':unit(6,variants,prefix(6),workers=6),'trim03':unit(3,variants[1:2],prefix(3))}
 publish('17pregrasp',tasks,'Apply identical smooth positive-error policy at nominal t=-119, before jaw closure. Forward demand 8 mm/s maximum, original station and all thresholds unchanged. First use observed positive case for duration search plus the first no-move crosscheck on the negative case. No actual position input. Compare later commanded and achieved motion.')
```

## angle6.py

源文件 SHA-256 为 `bb43a85b01c8b435a7d7f010977007a269e2eea384269eff2effee1ec0a93cae`。

```python
from positive import *
def sweep(deg):
 return [positive('r%d'%deg,turn_deg=deg),positive('e%d'%deg,turn_deg=deg,back=4.,ease=250)]
if __name__=='__main__':
 items=sum((sweep(x) for x in (10,12,15,18,21,24)),[])
 emit('10angle',{f'angle{i:02}':job(i,items,prefix(i),workers=6) for i in (3,6)},
 'Extend signed yaw study at fixed 120 to 250 nominal ticks. Pre-checked bounds. Pair no unload and 4 mm late unloading. Score by count of E12 across both roots, then minimax force/6 and TCP/5 among successful rows, then smaller yaw. No single-root switching.', ['turn6.py'])
```

## calibrate.py

源文件 SHA-256 为 `f2f68239e9ed76636e2546289933d90578de0f8b4eb8ecc22bc020e38dc61f71`。

```python
from register import register
jobs={f'posture_{s}_{m}':dict(worker='posture_run.py') for s in ('pull','push') for m in ('height','pitch','roll','hp','hpr','whole','mirror')}
jobs['posture_gate']=dict(worker='posture_run.py',needs=list(jobs))
register('01posture',jobs,['posture_control.py'],'Paired no-load commissioning. Check elevation, pitch, roll and wheels in combination before expanding the actuation envelope.')
```

## depth_plan.py

源文件 SHA-256 为 `d87b536d9ccadfede94baa00a4d3bf0d54084541dc7fe3fd18789a8a287a0741`。

```python
from full6 import *
def depth(name,**kw):
 cfg=dict(axial_observer='tx9',target=2.,max_depth=1.45,depth_gain=1.)
 cfg.update(kw);return method(name,**cfg)
def job6(i,items,p=None,workers=1,**kw):
 x=paired(i,items,p,workers,**kw);x['worker']='depth_run.py';return x
def submit6(name,jobs,note,extra=()):
 study(name,jobs,note,['deeper.py','regulate6.py','turn6.py',*extra])
if __name__=='__main__':
 tasks={f'wait{i:02}':paired(i,[exact('stable',axial_observer='tx9',extra_ticks=20)],priority=2) for i in (3,6,7)}
 for i in (3,6):
  items=[depth('gain'+str(n),depth_gain=g) for n,g in enumerate((.65,1.,1.45,1.90))]
  items+=[depth('early',depth_gain=1.45,turn_at=103,turn_finish=238),depth('held',depth_gain=1.45,retain=1.8)]
  tasks[f'deeper{i:02}']=job6(i,items,prefix(i),workers=4)
 submit6('13depth',tasks,'Use previous onboard station estimate and current TCP FK at pregrasp t=-100. No scene ID or hidden geometry, single horizontal x target at the known handle. Preserve deeper entries. Extra image-confirmed 20 calm ticks for both high roots and a low control from frame zero.')
```

## domain6.py

源文件 SHA-256 为 `490704d28b3f3f5acb5bf027f8c3f357d901b80ffdf142b4f0bd55e7b2122bd6`。

```python
"""Fresh 2 x 2 physical and motion challenge; same fixed law throughout."""
from panel6 import *
import random
rnd=random.Random(121206)
tasks={}
for i,arm in [(49,'low_carry'),(53,'high_carry')]:
 damping=round(rnd.uniform(.22,.38),6)
 scale=round(rnd.uniform(.8,1.),6)
 for l,lo,hi in [('hi',2.75,3.2),('mid',1.30,1.94),('lo',.15,.55)]:
  mu=round(rnd.uniform(lo,hi),6)
  for env in (0,1):
   for move in (0,1):
    src=dict(index=i,load=l)
    if env:src.update(friction=mu,damping=damping)
    if move:src.update(arm=arm,scale=scale)
    k=f'dom{i}_{l}_{env}{move}'
    tasks[k]=conditions(src,[ref(),policy()],priority=15)
formal('22domain',tasks,'Predeclared seed 121206. Two independent pull25 roots; 3 loads times reference or continuous friction/damping and reference or non-nominal carry. Low or high held per root to preserve within-root matching. Same exact Refined and mixed policy as panel. Report paired switches and measured arm path changes. No altered geometry claim.')
```

## dose.py

源文件 SHA-256 为 `576b350878421b15250102acebce0b7af314d047049173ca5bf7088a0b545fe7`。

```python
from wave import *
def control(name,**updates):
 z=dict(previous['pull15'],id=name,mode='axial',sense='body5',boost=.90,firm=1.7,fade_at=180,back=3.5,ease=260,
        new_z=.0035,new_pitch=.0035,new_roll=.0025,d0=1.2,ds=3.2,radial=1.0)
 z.update(updates);return z
def job(src,items,pre=None,workers=1,**kw):
 s=spec(src,items,pre,workers,**kw);s['worker']='drift_run.py';return s
def emit(name,jobs,note):
 submit(name,jobs,note,['drift6.py'])
if __name__=='__main__':
 items=[control('conv'),control('attn',sense='tx9'),control('clockD',sense='tx9',drift='time'),control('zeroD',sense='tx9',drift='none'),
        control('fast',boost=1.35,firm=1.,radial=1.4),control('calm',boost=.62,firm=.5,radial=.25)]
 emit('05axial',{f'axial{i:02}':job(i,items,prefix(i),workers=5) for i in (3,6)},
     'Feedback uses the last completed cycle projected onto previous TCP z. Identical coefficients 0.18781047 and 0.07461221 for all models. Use D as a scheduling feature, never a safety limit. Preserve the original RZ load startup, followed by extra posture, grip, advance and late relief. Compare time only and no accumulation holding the initial TX9 observer fixed.')
```

## film.py

源文件 SHA-256 为 `b42cd98ab959c2fcf8da6b55e3bf309168fe9adcd364787047136765923fbe6e`。

```python
from register import register
def film(tag,pairs):
 tasks={}
 for key,pair in pairs.items():
  base=dict(worker='movie6.py',pair=pair,parts=7)
  seg=[key+'_'+str(i) for i in range(7)]
  for i,n in enumerate(seg):tasks[n]=dict(base,part=i,priority=17)
  tasks[key]=dict(base,segments=seg,needs=seg,priority=3)
 register(tag,tasks,[],'Recorded native full starts only; synchronized 25 fps real time, 500 Hz evidence, no new integration.')
if __name__=='__main__':
 film('15replay',dict(film03='D005:frozen03:forward|old03_hybrid:hybrid',leg03='hyb03_no_leg:no_leg|old03_hybrid:hybrid'))
```

## full6.py

源文件 SHA-256 为 `9e50266e268fd381828ea903d046ce89e09a714be90960918846f82185f52f52`。

```python
from reg import *
def exact(name='conv',**kw):
 return method(name,**kw)
def ref():return dict(id='refined',mode='ref',task=previous)
def compare():
 return [exact(),exact('tx9',sense='tx9'),exact('tx5',sense='tx5'),exact('conv9',sense='body9'),
  exact('hybrid',axial_observer='tx9'),exact('analytic',sense='analytic'),exact('clock',sense='clock'),
  exact('arm',vx=0.,wz=0.,height=0.,pitch=0.,posture='none'),exact('no_leg',height=0.,pitch=0.,posture='none'),
  exact('no_wheel',vx=0.,wz=0.),exact('time',drift='time',axial_observer='tx9'),
  exact('no_sum',drift='none',axial_observer='tx9')]
if __name__=='__main__':
 jobs={}
 for i in (3,6):
  for item in compare()+[ref()]:
   name=item['id'];jobs[f'old{i:02}_{name}']=paired(i,[item],priority=3 if name in ('conv','tx9','hybrid','refined') else 9)
 for i in (4,5,7,8):
  jobs[f'reg{i:02}']=paired(i,[exact(),exact('hybrid',axial_observer='tx9')],priority=6)
 study('12full',jobs,'First hard recovery. Freeze u8 as central unload magnitude on the 03/06 hard pair. Independent world per full start. Same control gains: D005 Refined, body5/9, TX5/9, axial TX9 after body5 startup, analytical, fixed clock, time-only and no accumulation, arm-only, posture removal and wheel removal. Additional 25 degree regressions. No blind identities.', ['turn6.py'])
```

## fullalign.py

源文件 SHA-256 为 `47f5886e43344108da216ab1f92c80cdb81f22a6e44098b89e0c14241981eca8`。

```python
from align import *
def chosen(id='hybrid',**kw):
 base=dict(extra_ticks=20,pre_end=-48)
 base.update(kw)
 return setting(id,**base)
def ablate(label):
 update=dict(no_leg=dict(posture='none',height=0.,pitch=0.,pre_z=0.,pre_pitch=0.),
  no_wheel=dict(pre_v=0.,vx=0.,wz=0.),arm=dict(posture='none',height=0.,pitch=0.,pre_v=0.,vx=0.,wz=0.),
  tx9=dict(sense='tx9'),conv=dict(axial_observer='body5'),clock=dict(sense='clock',axial_observer='clock',drift='time',scheduled_pose=True),
  analytic=dict(sense='analytic',axial_observer='analytic'),time=dict(drift='time'),fixed=dict(scheduled_pose=True),
  zeroD=dict(drift='none'),no_trim=dict(pre_v=0.))
 return chosen(label,**update[label])
if __name__=='__main__':
 tasks={f'aligned{i:02}':unit(i,[chosen()],priority=1) for i in range(3,9)}
 for i in (6,7,8):
  tasks[f'pitch{i:02}']=unit(i,[chosen('pitch',pre_end=-30,pre_z=-.0016,pre_pitch=.0023)],priority=5)
 for label in ['arm','no_wheel','no_leg','fixed','time','zeroD','tx9','conv','analytic','clock']:
  tasks['remove06_'+label]=unit(6,[ablate(label)],priority=7)
 publish('18aligned',tasks,'v48 full six-condition validation. One trim rule from measured XY before grip; 20 additional stable samples, light-load bypass, common reaction and displacement controller. Priority v48 by same-source normalized maximum and no additional posture before grip. Contrast with positive-side pre-pitch and isolated removals. No-trim outcomes reuse the existing gated rows. Pure clock uses the original time reference and combined deterministic actuator demand.')
```

## grip6.py

源文件 SHA-256 为 `080bf7d11bc98d76ee28946a885dfde6438cb27e85763aee52db8fca33612674`。

```python
from shape import *
items=[
 shape('g6',firm=6.),shape('g8',firm=8.),shape('g8early',firm=8.,start=72,window=48),
 shape('g6drive',firm=6.,boost=.6,start=84,window=55),
 shape('g6rise',firm=6.,boost=.5,radial=1.,up=1.1,new_z=.004,new_pitch=.002,new_roll=.002),
 shape('g6feed',firm=6.,boost=.52,radial=-1.,new_z=.004,new_pitch=.002,new_roll=-.002),
 shape('g4pressure',firm=4.,boost=.33,fade_at=200,back=4.,ease=238,radial=1.5,up=1.,start=78,window=58),
 shape('g4fast',firm=4.,boost=.67,fade_at=186,radial=.6,up=1.2,start=70,window=76)]
if __name__=='__main__':
 emit('07grip',{f'grip{i:02}':job(i,items,prefix(i),workers=6) for i in (3,6)},
 'Follow up 19.82 degrees. Longer closure adjustment after accelerating, stagger pressure and force-scheduled advance. Fixed joint limits and hinge. Compare active posture with phase support, signed compensations and bounded extra grip.')
```

## load_plan.py

源文件 SHA-256 为 `da8e69d0f8e1f89492284ba3d66e32383388de99f77125da2f11ae2b7041bc75`。

```python
from depth_plan import *
def entry(name,**kw):
 z=dict(depth_gain=0.,delayed_yaw=True)
 z.update(kw)
 return depth(name,**z)
def run(src,items,pre=None,workers=1,**kw):
 s=job6(src,items,pre,workers,**kw);s['worker']='load_run.py';return s
def wave6(tag,tasks,note,extra=()):
 submit6(tag,tasks,note,['load6.py','deeper.py',*extra])
if __name__=='__main__':
 tasks={}
 for i in (3,6):
  for k,params in [('no_leg',dict(posture='none',height=0.,pitch=0.)),('no_wheel',dict(vx=0.,wz=0.)),
                   ('arm',dict(vx=0.,wz=0.,height=0.,pitch=0.,posture='none')),('fixed',dict(scheduled_pose=True))]:
   tasks[f'hyb{i:02}_{k}']=run(i,[entry(k,delayed_yaw=False,**params)])
 for i in (4,7):
  tasks[f'light{i:02}']=run(i,[entry('skip'),entry('approach',light_advance=1.,light_center=1.),entry('assist',light_advance=2.,light_center=-1.,light_up=-1.1)])
 wave6('14hybrid',tasks,'Complete full hybrid component comparisons against old03/06_hybrid. Keep early sensor and TX9 integral; remove independent components or replace posture by nominal clock pulse. Low-load pilot suppresses secondary wrist turn only by the observed early light-load weight; compare retreat and vertical trim. No per-root routing.')
```

## panel6.py

源文件 SHA-256 为 `8d454dff1a79fbe5dcb7c50ff62e34a74610a87fae178b36ad2585343e7659ea`。

```python
from pitch import *
from register import E
def policy(name='policy'):
 current=pitch() if name=='policy' else drop(name)
 current.pop('id')
 return dict(id=name,routes=dict(pull15=dict(previous['pull15'],mode='adaptive'),pull25=current,push='K'))
def conditions(src,items,priority=10,**kw):
 x=unit(src,items,priority=priority,**kw);x['worker']='team6_run.py'
 return x
def formal(name,tasks,description):
 publish(name,tasks,description,['team6_run.py','align6.py'])
def approve():
 s=json.loads((E/'status.json').read_bytes())['results']
 for i in range(3,9):
  r=s[f'pitch{i:02}']['rows'][0]
  assert r['cfg']==policy()['routes']['pull25'] and r['full'] and not r['early'] and r['from_zero'] and r['prefix_equal']
if __name__=='__main__':
 approve()
 jobs={};controls={}
 for i in [41,45,40,44,42,46,43,47]:
  for level in ('hi','mid','lo'):
   src=dict(index=i,load=level)
   name=f'panel{i}_{level}'
   jobs[name]=conditions(src,[dict(id='K'),ref(),policy()])
   if i%4==1:
    labels=['analytic','conv','tx9','clock','arm','no_leg','no_wheel','fixed','time','zeroD','no_trim']
    controls[f'cut{i}_{level}']=conditions(src,[policy(l) for l in labels],priority=14,needs=[name])
 formal('20panel',jobs,'After 6/6 clean E12 in the 25 degree development series, lock the same pitch controller for all pull25 cases. Unchanged prior pull15 law and push K. Eight disjoint roots by commanded task, three loads, full K vs D005 Refined vs new. Count early separately. Never use these outcomes for choosing this policy.')
 formal('21ablate',controls,'Same primary pull25 sources and frozen gains. Eleven full reference controls on every condition. Single estimator controls include their own axial integral, aided control swaps only the integral or the named component. No removal of original balance controller.')
```

## pitch.py

源文件 SHA-256 为 `b75f277828883fed45fdc863cefe46c5b20ed7dc9df02c623df1f0bceff75a03`。

```python
from fullalign import *
def pitch(name='pitch',**kw):
 cfg=dict(pre_end=-30,pre_z=-.0016,pre_pitch=.0023)
 cfg.update(kw);return chosen(name,**cfg)
removal={
 'analytic':dict(sense='analytic',axial_observer='analytic'),
 'conv':dict(axial_observer='body5'),'tx9':dict(sense='tx9'),
 'clock':dict(sense='clock',axial_observer='clock',drift='time',scheduled_pose=True),
 'arm':dict(pre_z=0.,pre_pitch=0.,pre_v=0.,height=0.,pitch=0.,posture='none',vx=0.,wz=0.),
 'no_leg':dict(pre_z=0.,pre_pitch=0.,height=0.,pitch=0.,posture='none'),
 'no_wheel':dict(pre_v=0.,vx=0.,wz=0.),'fixed':dict(scheduled_pose=True),'time':dict(drift='time'),
 'zeroD':dict(drift='none'),'no_trim':dict(pre_v=0.,pre_z=0.,pre_pitch=0.),
 'no_pre_pose':dict(pre_z=0.,pre_pitch=0.),'no_pre_v':dict(pre_v=0.),
 'no_loaded_v':dict(vx=0.,wz=0.),'no_loaded_pose':dict(height=0.,pitch=0.,posture='none')
}
def drop(label):return pitch(label,**removal[label])
if __name__=='__main__':
 jobs={f'pitch{i:02}':unit(i,[pitch()],priority=1) for i in (3,4,5)}
 for name in removal:
  # gated06 is the known no-trim control. New methods isolate phase-specific roles with identical clocks.
  if name=='no_trim':continue
  jobs['cause06_'+name]=unit(6,[drop(name)],priority=3 if name.startswith('no_') else 6)
 for name in ['arm','no_leg','no_wheel','fixed','time','zeroD','tx9','conv','analytic','clock']:
  jobs['cause03_'+name]=unit(3,[drop(name)],priority=7)
 publish('19pitch',jobs,'Uniform pitch policy. Preserve full 06-08 results from 18aligned and verify same parameters on 03-05. Match every removal with fixed pre_end=-30 including no pre posture, no pre velocity, no loaded velocity, no loaded posture. First stable permit uses 71 ticks. Mixed body5 plus TX9 drift. Retain v48 separately.')
```

## positive.py

源文件 SHA-256 为 `8b1318cce8b239dc41da0c74ce6d0f6a6473c3a817f52117088ba06e1d0edad4`。

```python
from shape import *
def positive(name,**kw):
 cfg=dict(turn_deg=8.,firm=4.,boost=.35)
 cfg.update(kw)
 return shape(name,**cfg)
if __name__=='__main__':
 a=[positive('carry'),positive('advance',boost=.5,firm=3.,start=105,window=52),positive('ease',back=4.,ease=246),positive('continuous',firm=4.5,start=78,window=70,boost=.24),
    positive('attn',sense='tx9'),positive('fixed',drift='time'),positive('post',new_z=.0044,new_pitch=.003,new_roll=.0028),
    positive('lift',up=.5,radial=.8,boost=.25,firm=3.5)]
 emit('09positive',{f'positive{i:02}':job(i,a,prefix(i),workers=6) for i in (3,6)},
      'Positive rather than negative turn maintained progress at the same force. Combined 8 deg additional wrist turn with late force-driven squeeze, controlled clock change, early unloading, body compensation and small radial positioning. Compare time schedule and tx9 with the same force calibration.', ['turn6.py'])
```

## reg.py

源文件 SHA-256 为 `fa9cfb99d359c9a1885134dae773f48498e1a723e307017b88025d15ae0c74e7`。

```python
from positive import *
def method(name,**kw):
 a=dict(turn_deg=12.,onset=342,duration=16,relief=8.)
 a.update(kw)
 return positive(name,**a)
def paired(i,items,pre=None,workers=1,**kw):
 s=spec(i,items,pre,workers,**kw);s['worker']='reg_run.py';return s
def study(tag,tasks,note,extra=()):
 submit(tag,tasks,note,['shape6.py','turn6.py','regulate6.py',*extra])
if __name__=='__main__':
 a=[method('u6',relief=6,duration=12),method('u8'),method('u11',relief=11,duration=20),method('later',onset=352,relief=9,duration=14),
    method('firm',retain=4.),method('keep',retain=2.5,fastmiddle=.35),method('speed',fastmiddle=.55),
    method('hybrid',axial_observer='tx9',retain=2.5,fastmiddle=.35)]
 study('11terminal',{f'end{i:02}':paired(i,a,prefix(i),workers=6) for i in (3,6)},
       'Original r12 until the specified change. Count actual control ticks for unloading across the shortened clock. Compare 6/8/11 mm, 12–20 cycle taper, retained pressure and later mid-arc rate; compare observer over cumulative displacement only.')
```

## retained.py

源文件 SHA-256 为 `6d7f9c68581f9de634ceaf28c483578287f58cb9ff908f4c76c0e44611d5790f`。

```python
from load_plan import *
def options():
 z=dict(new_z=.0044,new_pitch=.003,new_roll=.0025)
 return [entry('post',**z),entry('retain',carry=.65,**z),entry('fixed',posture='fixed',carry=.65,**z),
  entry('contract',new_z=-.0014,new_pitch=-.005,new_roll=-.0025,carry=.65),
  entry('transfer',new_z=.002,new_pitch=.002,new_roll=.0018,carry=.65),
  entry('clock',carry=.65,**z,drift='time')]
if __name__=='__main__':
 tasks={f'keep{i:02}':run(i,options(),prefix(i),workers=5) for i in (3,6)}
 for i in range(3,9):
  tasks[f'gated{i:02}']=run(i,[entry('delay20',extra_ticks=20)],priority=8)
 wave6('16retain',tasks,'No estimator change. Test 0.65 of predicted hand displacement due to additional load-driven posture vs RZ-only stabilization, timed posture and time-based D. Independently test a single low-load wrist bypass with an added 20 stable ticks on all six pull25 from frame zero.')
```

## second.py

源文件 SHA-256 为 `a67dfe945f18bc2003f893acf8e86de956cfe6e9165d24618b08c61e547e8768`。

```python
from register import register
jobs={f'tx-{k}':dict(worker='tx_run.py',needs=[f'tx-train-{s}' for s in (4101,4102,4103)],priority=1) for k in ('eval','shift')}
register('02eval',jobs,['tx_model.py','tx_eval.py'],'Independent causal deployment checks and matched evaluation, familiar and unseen motions kept separate.')
jobs={f'posture2_{s}_{m}':dict(worker='posture2_run.py',needs=['posture_gate']) for s in ('pull','push') for m in ('small','smallrev','smallflat','plus','minus','flat','yaw')}
jobs['posture2_gate']=dict(worker='posture2_run.py',needs=list(jobs))
register('03combination',jobs,['posture_control.py','posture_run.py'],'Retain first negative combined velocity result; test smaller and larger wheel/posture combinations independently.')
```

## shape.py

源文件 SHA-256 为 `3b53d4b88953437b7599e729fd89d838e513b2f15bb8b7708d68560418411b54`。

```python
from wave import *
def shape(name,**updates):
 a=dict(previous['pull15'],id=name,mode='axial',sense='body5',boost=0.,firm=0.,back=0.,ease=256,
        new_z=0.,new_pitch=0.,new_roll=0.,d0=1.1,ds=3.1,radial=0.,start=91,window=42)
 a.update(updates);return a
def job(src,items,pre=None,workers=1,**kw):
 s=spec(src,items,pre,workers,**kw);s['worker']='shape_run.py';return s
def emit(tag,jobs,note,extra=()):submit(tag,jobs,note,['shape6.py',*extra])
if __name__=='__main__':
 a=[shape('steady',boost=.55),shape('surge',boost=1.1),shape('sprint',boost=1.6,window=58),shape('relief',back=6.,ease=185),
    shape('grip',firm=3.),shape('posture',new_z=.004,new_pitch=.003,new_roll=.0025),
    shape('plus',boost=.9,firm=.5,new_z=.004,new_pitch=.003,new_roll=.0025,radial=1.,up=1.),
    shape('minus',boost=.9,firm=.5,new_z=.004,new_pitch=.003,new_roll=.0025,radial=-1.,up=1.)]
 emit('06sustain',{f'stay{i:02}':job(i,a,prefix(i),workers=5) for i in (3,6)},
 'Use original D005 limited startup through t91. Compare independent acceleration, grip, relief, active posture and sign-paired additional radial targets in the IK call. Coefficients fixed and prior-cycle update. Verify actual first divergence vs D005.')
```

## short_more.py

源文件 SHA-256 为 `3d2f8945d707415635576a3ba6884b99ed395ae2ddb32c7ea5c71cad825962f6`。

```python
from short_plan import *
from register import E
def main():
 rows=[json.loads((E/'status.json').read_bytes())['results'][f'short{i}']['rows'] for i in (0,9,8,12,16,20)]
 assert all(x[0]['id']=='pull8' and x[3]['id']=='earlier' for x in rows)
 assert [x[0]['full'] for x in rows]==[True,True,True,False,True,False]
 assert all(x[3]['peak']<=6. and x[3]['full']==x[0]['full'] for x in rows)
 items=[short('pull8'),short('earlier',6.,72,20)]
 tasks={}
 for i in (0,1,2,9,10,11,8,12,16,20):
  src=i if i in (0,1,2,9,10,11) else dict(index=i,load='hi')
  tasks[f'oldshort{i}']=j(src,items,priority=16)
 issue('26shortold',tasks,'Keep preregistered first tied method pull8. Distinct pressure-risk comparison earlier has all prior full-run peaks <=6 N and the same gains. Re-evaluate 10 old conditions from zero, no tuning. Report release separately and assess at the original 2 ms.')
 fresh={}
 for i in (56,60):
  for l in ('hi','mid','lo'):
   k=f'newshort{i}_{l}'
   fresh[k]=j(dict(index=i,load=l),[dict(previous['pull15'],id='refined'),*items],priority=18)
   fresh[k]['needs']+=list(tasks)
 issue('27shortnew',fresh,'One independent transfer panel of two additional pull15 roots, three loads. Full starts. Keep original ranking irrespective of release risk. No change to the primary motion. Fresh decisions are not used for selection.')
if __name__=='__main__':main()
```

## short_plan.py

源文件 SHA-256 为 `030ca470748ed73e3ef4d205e06732937d0cd42cdce35b5636f108ffaafc35f6`。

```python
from wave import *
def short(id,mm=8.,remaining=57,length=16):
 return dict(previous['pull15'],id=id,mm=mm,remaining=remaining,length=length)
def j(src,items,pre=None,w=1,build_prefix=False,priority=12):
 z=spec(src,items,pre,w,priority=priority)
 if build_prefix:z['mode']='fork'
 z['worker']='short_run.py'
 return z
def issue(name,tasks,note):
 submit(name,tasks,note,['short6.py'])
if __name__=='__main__':
 items=[short('pull8'),short('pull6',6.,57,12),short('later',9.,47,14),short('earlier',6.,72,20)]
 jobs={}
 for i in [8,12,20,16]:
  jobs[f'short{i}']=j(dict(index=i,load='hi'),items,w=2,build_prefix=True)
 for i in [0,9]:
  jobs[f'short{i}']=j(i,items,'D005:entry%02d'%i,w=2)
 issue('25short',jobs,'Independent appendix. Transfer only measured terminal relief into the frozen 15 degree strategy. Compare initial two high successes and old D005 08/12/16/20 high failures or successes. Four shared settings by remaining nominal ticks, physical ramp duration. Rank by gains vs previous, loss, new violations then declared order. No D006 new-panel selection. Evaluate low and middle regression separately.')
```

## timing_new.py

源文件 SHA-256 为 `91de4c27cae34632a053abdf26df1ca66531fb62cc30b3dc93ddf8fff1f723eb`。

```python
from timing_plan import *
from register import E
def main():
 s=json.loads((E/'status.json').read_bytes())
 for i in range(3,9):
  rows=s['results'][f'timing{i:02}']['rows']
  assert rows[0]['id']=='adaptive' and rows[0]['clean_full'] and not rows[0]['violations']
 tasks={}
 for i in (57,61):
  for l in ('hi','mid','lo'):
   tasks[f'relief{i}_{l}']=stamp(dict(index=i,load=l),[pitch('prior'),*approaches()])
 schedule('29timingnew',tasks,'Two additional disjoint pull25 development roots. The 342 nominal index, displacement-based lead, fixed six-cycle lead and the identical lead rule fed by convolution. All from zero. Hold all gains and switch definitions. No further selection.')
if __name__=='__main__':main()
```

## timing_plan.py

源文件 SHA-256 为 `17f0fd81906f0d55f3ab4408ec23a167310ef0067ccb6e83e903352ffa311aee`。

```python
from pitch import *
def approaches():
 return [pitch('adaptive',timing='dose'),pitch('fixed6',timing='fixed6'),pitch('convD',timing='dose',axial_observer='body5')]
def stamp(i,c,**options):
 z=unit(i,c,**options);z['worker']='timing_run.py';return z
def schedule(tag,jobs,note):publish(tag,jobs,note,['timing6.py','align6.py'])
if __name__=='__main__':
 jobs={f'timing{i:02}':stamp(i,approaches(),priority=16) for i in range(3,9)}
 schedule('28timing',jobs,'Separate, bounded 25 degree appendix. Reuse the frozen 342 references pitch03 to pitch08 without replaying them. Before each action estimate a nominal step displacement from the last two schedule indices, clip [1,2.5]. Lead in physical ticks = 4*smooth((D-6.6)/1.8)+4*smooth((D-8)/1) vs fixed 6 and D from body5. Floor index 324. Keep 8 mm and 16 physical ticks. No panel45 rerun, no blind tests. Freeze all comparisons, proceed to 2 independent roots only if adaptive has no new penalty relative to pitch on the old six.')
```

## train.py

源文件 SHA-256 为 `516b52580e5e49188ed36101428576e3f0d84ffcdf642f69c8c7aaef58473fd5`。

```python
from register import register
jobs={f'tx-train-{s}':dict(worker='tx_run.py',seed=s,priority=0) for s in (4101,4102,4103)}
register('00transformer',jobs,['tx_model.py'],'Train shared D004 mixed histories with matching seeds, labels, draws and update budget. Two masked attention networks per seed; independent process reload. No model selection from development data.')
```

## turn_plan.py

源文件 SHA-256 为 `b1c8672f38684de915fde86b9bb7488ddb1d92407594980c837b41e8e7f84020`。

```python
from shape import *
if __name__=='__main__':
 a=[shape(name,turn_deg=v) for name,v in [('neg12',-12.),('neg6',-6.),('pos4',4.),('pos8',8.)]]
 a+=[shape('ng',turn_deg=-6.,firm=4.,boost=.35),shape('pg',turn_deg=4.,firm=4.,boost=.35)]
 emit('08turn',{f'turn{i:02}':job(i,a,prefix(i),workers=5) for i in (3,6)},
      'Preserve the solved +5 degree nominal path through nominal begin4+120. Compare isolated signed yaw increments and then combined late grip and limited boost. Retain actual command separation and radial drift. Geometric feasibility is not physical passage.', ['turn6.py'])
```

## wave.py

源文件 SHA-256 为 `d20c7509c4b452cd23fb3a793aa2d232909e0746906c7305ae63ed9a8a392110`。

```python
from register import register,E
import json
previous=json.loads((E.parents[1]/'IROS-D005/execution/plans/24refine.json').read_bytes())['tasks']['phase16_lo']['candidates'][1].copy()
previous.pop('id')
def spec(src,items,pre=None,workers=1,priority=10,needs=(),**kw):
 x=dict(worker='n6_run.py',source=src,mode='fork' if pre else 'full',candidates=items,workers=workers,priority=priority,needs=['tx-eval','posture2_gate',*needs],require={'tx-eval':'qualified','posture2_gate':'qualified'},**kw)
 if pre:x.update(prefix_from=pre)
 return x
def submit(tag,tasks,notes,files=()):
 register(tag,tasks,['n6_source.py','posture_control.py','act6.py','tx_model.py',*files],notes)
def prefix(i):return 'D005:'+{3:'wrist03',6:'entry06'}[i]
def long(name,**updates):
 cfg=dict(previous['pull15'],id=name,mode='long',sense='tx9',roll=.0025,height=-.0028,pitch=.004,rate=.76,surge=.48,ramp_at=58,ramp_ticks=43,squeeze=1.8,fade_at=196,raise_mm=2.8)
 cfg.update(updates)
 return cfg
if __name__=='__main__':
 items=[long('speed'),long('firm',extra_grip=-2.7,squeeze=2.3,rate=.85,surge=.55),
        long('late',surge=.70,ramp_at=74,ramp_ticks=50,inward=-4.1,fade_at=211),
        long('reverse',roll=-.0025,surge=.65,rate=.86,pre=-.68),
        long('prior',sense='body5'),long('arm',vx=0.,wz=0.,posture='none')]
 submit('04first',{f'first{i:02}':spec(i,items,prefix(i),workers=3) for i in (3,6)},
        'First transfer: continuous time filtered 3-axis posture and acceleration under measured load, accelerate after startup; compare signed roll, grip, arm-only and body5 substitute. Reuse sealed D005 sources, no grading change. Full suffix.')
```
