# D005 的历史计划生成源码

下列内容保留生成开发计划时的变量、继承关系和消融定义。仅供阅读。历史运行以已签发的 plans JSON 和运行分支上的控制源码为准。原本地提交器、会话身份和服务器管理脚本不在这里执行。

## activate_once.py

源文件 SHA-256 为 `8411e6f95f86a1cd744f7a04c9e31b2061af16dcffdf4166c15fe655dd45eb02`。

```python
from team import *
jobs={}
for i in (3,6):
 candidate=dict(plan()['pull15'],after=25,slope=.0015,id='earlier',late_mm=4.)
 q=native_spec(i,[candidate],'wrist03' if i==3 else 'entry06')
 q['worker']='longactivation_run.py'
 jobs[f'unload{i:02}']=q
launch('33activation',jobs,'One final matched intervention check, limited vs earlier. Original late onset 256 was not reached by the three H25 schedules that included unloading. Move the same bounded 4 mm unloading onset to 158 on both sources to test actual authority before the prior position failures. No further sweep.',extra=['high_run.py','revision_run.py','yaw_seed.py','steer_run.py','team_run.py','catch_run.py'])
```

## blend.py

源文件 SHA-256 为 `06726bc6219aabc8f8975c515c02fcd3e75e7dc7cf47f8953ca2dddc661c67bd`。

```python
from j09 import *
def tune(id,**kw):
 a=dict(J09,id=id,smooth=.00016)
 a.update(kw)
 return a
def mix(i,seq,pre=None,**kw):
 k=job(i,seq,pre,**kw)
 k.update(worker='blend_run.py')
 return k
def launch(tag,tasks,notes,extra=()):
 wave(tag,tasks,notes,extra=['high_run.py','revision_run.py','yaw_seed.py','blend_run.py',*extra])
if __name__=='__main__':
 tasks={}
 for i in (0,9):
  tasks[f'slew{i:02}']=mix(i,[tune('limited'),tune('slow',smooth=.00009)],f'entry{i:02}')
 for i in (1,10,2,11):
  items=[tune('p'+str(n),lt=lt,lr=lr,lz=lz,mt=mt,mr=mr,mz=mz) for n,(lt,lr,lz,mt,mr,mz) in enumerate([
    (1.,2.,3.,1.,1.8,2.),(2.,3.,4.,1.5,2.5,3.),(0.,2.,2.,0.,2.,2.6),(4.,1.5,4.,2.,2.,3.2)])]
  tasks[f'blend{i:02}']=mix(i,items,f'fill{i:02}')
 launch('19blend',tasks,'J09 recovered both 3.2 Nm pull15 roots but lost both low and both medium cases. Prior five measured body5 tangential samples evaluated at ticks 12 and 47 control light and moderate corrections through smooth weights. Rate-limit independent posture at template rejoin. No true load input. Keep H3 intact.')
```

## catch_plan.py

源文件 SHA-256 为 `4363c5b8fa14dd7cd1a47267e6e37b74ee5441989a96d18a1903a39bbda187af`。

```python
from team import *
def revision(label,slope=.0015,limit=0):
 a=plan();a['id']=label
 a['pull15'].update(slope=slope,after=25,max_xy=limit)
 return a
def setupcase(src,candidates,priority=9):
 x=case(src,[],priority=priority);x.update(worker='catch_run.py',candidates=candidates);return x
def publish(tag,tasks,notes):
 launch(tag,tasks,notes,extra=['team_run.py','steer_run.py'])
if __name__=='__main__':
 jobs={}
 for l in ('mid','hi','lo'):
  for i,(tag,rate,limit) in enumerate([('s15',.0015,0),('s05',.0005,0),('s30',.003,0),('gate',.0015,.003)]):
   x=setupcase(dict(index=12,load=l),[revision(tag,rate,limit)])
   jobs[f'catch_{l}_{i}']=x
 publish('22catch',jobs,'Independent post hoc mechanism study on the impaired root only. A single constant threshold 25 prior consecutive IK rejections. Compare three correction-only vector slew limits (0.0015, 0.0005, 0.003 rad/tick) and a K fallback before wrist changes at measured 25-sample XY median above 3 mm. Prefer a rate rule with no loss vs K and no new failure type, then more recovered E12, then smaller peak utilization. Use fallback if smoothing remains unsafe. Never change the completed 20transfer record.')
```

## correct_clock.py

源文件 SHA-256 为 `5e93017c7b9d5104f7a90d19fb36400d9b0b5f0cc04c6072a670ec007959505a`。

```python
from push_locked import z
from frozen import *
def allocate(src,prefix=None,controls=False):
 x=[dict(z,id='clock45',sense='clock',clock_force=4.5)]
 if controls:
  x.extend([dict(z,id='analytic',sense='analytic'),dict(z,id='arm',height=0.,pitch=0.,vx=0.,wz=0.)])
 q=native_spec(src,x,prefix=prefix,full=not prefix)
 q['worker']='clock_push_run.py'
 return q
jobs={}
for i in (19,23):
 jobs[f'fixed{i}']=allocate(dict(index=i,load='hi'),f'postpush{i}')
for i in (27,31,35,39):
 for l in ('hi','lo','mid'):
  k=f'push{i}_{l}'
  jobs['fixed_'+k]=allocate(dict(index=i,load=l),controls=l=='hi')
  jobs['fixed_'+k]['needs'].append(k)
wave('30fixed',jobs,'The initial diagnostic clock held the 2.2 N default instead of carrying through the declared 4.5 N before the gate. Preserve those non-trigger rows as invalid for the intended comparison. Reissue only corrected controls, add 4.5 N clock on 12 new push conditions plus analytic and arm on 4 high conditions. Original body5, K, analytic and component ablations are unchanged.')
```

## fresh.py

源文件 SHA-256 为 `68760b03915c534e9dda81a0f70bbf9f1da0f0e47bff88f97a915d75600ace58`。

```python
from frozen import *
import json
from register import E
def main():
 s=json.loads((E/'status.json').read_bytes())
 d=json.loads((E.parents[1]/'IROS-D004/execution/panel.json').read_bytes())['K']
 b=[s['results'][f'frozen{i:02}']['rows'][0] for i in range(12)]
 for x,y in zip(b,d):
  assert x['cfg']=={k:v for k,v in FROZEN.items() if k!='id'}
  assert x['from_zero'] and x['prefix_equal'] and x['K_trace']==y['trace'] and not x['truncated']
  assert not (y['full'] and not x['full']) and not (x['early'] and not y['early']) and not (set(x['violations'])-set(y['violations']))
 assert sum(r['full'] for r in b)>6
 jobs={}
 for index in (1,5,0,4,2,6,3,7):
  for label in ['mid','hi','lo']:
   src=dict(index=index,load=label)
   name=f'new{index:02}_{label}'
   jobs[name]=native_spec(src,[dict(id='K'),FROZEN],full=True,priority=12)
   if index%4<2:
    controls=ablations()
    # Mid: disabling each active component. All resistance bands: constant and analytical input.
    controls=[q for q in controls if q['id'] in ('clock','analytic') or (label=='mid' and q['id']!='no_force')]
    jobs['audit_'+name]=native_spec(src,controls,priority=14)
    jobs['audit_'+name]['needs'].append(name)
 wave('10new',jobs,'Locked after 8/12, zero loss or new adverse. Independent 8 fresh roots, 4 tasks x 2, three load levels. Both K and forward run from frame zero. Arm, no-leg, no-wheel in fresh middle pull. Clock and analytical controls at all three pull loads. No re-selection. Push no intervention by design.')
if __name__=='__main__':main()
```

## frozen.py

源文件 SHA-256 为 `1d0db2d3c2de188646873ac0dfd3c4f7de2be43d676103765c1bf3c94bbbb525`。

```python
from w07 import *
FROZEN=method('forward',tang=1.,pace=.65)
def ablations():
 a=FROZEN
 return [dict(a,id='clock',sense='clock'),dict(a,id='no_force',sense='none'),dict(a,id='analytic',sense='analytic'),
         dict(a,id='arm',vx=0.,wz=0.,height=0.,pitch=0.),dict(a,id='no_leg',height=0.,pitch=0.),dict(a,id='no_wheel',vx=0.,wz=0.)]
if __name__=='__main__':
 p={f'frozen{i:02}':native_spec(i,[FROZEN],full=True) for i in range(12)}
 wave('08frozen',p,'Fixed across 12 source-matched K. Two full fork gains, then smallest observed maximum of force/6 and TCP/5 across both medium pull25 roots. Version forward frozen before frame-zero 12. No post-selection replacements.')
 jobs={}
 for i in (5,8):
  for cfg in ablations():
   jobs[f'ab{i:02}_'+cfg['id']]=native_spec(i,[cfg],f'entry{i:02}')
 for i in (0,3,6,9):
  jobs[f'time{i:02}']=native_spec(i,ablations()[:1],f'entry{i:02}' if i!=3 else 'wrist03')
 for task in ['pull15','pull25']:
  for load in ['low','mid','high']:
   src=f'domain-train-{task}-00-mix_{load}_reference'
   jobs[f'counter_{task}_{load}']=native_spec(src,[FROZEN,*ablations()[:1]])
 wave('09controls',jobs,'Preset calibration diagnostics. Two recovered roots with constant clock, no estimate, analytic, arm only, no posture, no wheel; high-load clock adverse controls. D004 counterexample roots in all three load strata. Screening evidence only.')
```

## h2.py

源文件 SHA-256 为 `125caf01bd656498512fff0f06768303e9f20ecaaabf1a8b0e18d81b2a3f2968`。

```python
from high_plan import *
def candidates():
 out=[]
 for idx,(rot,pre,relief,grip,rate,at,rise,late) in enumerate([
   (0,-.48,-3.8,-2.,.44,22,44,236),(0,-.48,-3.8,-3.5,.38,80,55,265),
   (5.,0.,-3.6,-2.,.37,26,40,245),(5.,0.,-3.6,-2.,.14,110,45,250),
   (0,-.55,-5.,-3.,.52,34,75,250),(5.,0.,-5.,-2.5,.50,35,85,230),
   (0,-.48,-4.,-3.5,.13,108,44,235),(5.,0.,-3.,-4.,0.,100,45,255)]):
  out.append(high('H%02d'%idx,orientation=rot,pre=pre,inward=relief,extra_grip=grip,
         rate=rate,accelerate=at,rise=rise,fade_at=late,soft=0.,raise_mm=1.8 if rot else 1.2,attenuation=.16))
 return out
if __name__=='__main__':
 a=candidates()
 issue('15sustain',{f'h2_{i:02}_{j}':setup(i,a[j:j+2]) for i in (0,9) for j in range(0,len(a),2)},
       'Follow-up on twelve H1 force excursions. Sustain radial relief past peak acceleration, compare earlier ramps with slow/late and unaccelerated runs. Test independently solved +5 degree nominal yaw and compensated height. Preserve grip and contact bounds.')
```

## h3.py

源文件 SHA-256 为 `3a3da6e22174949d973cb3d2a31d04304bd70e241f5387a1ec1c14294f6efc3f`。

```python
from high_plan import *
def candidates():
 out=[]
 # Earlier radial recovery to free final TCP margin. Increase pad depth and reduce exposure time under load.
 for idx,(rot,pre,relief,grip,rate,at,rise,late) in enumerate([
 (5.,-.75,-4.6,-2.5,.64,33,79,197),(5.,-1.1,-4.,-2.8,.61,26,83,188),
 (5.,-.9,-4.5,-2.,.73,30,80,189),(5.,-1.25,-4.3,-3.,.68,32,77,195),
 (0.,-.96,-3.7,-2.,.61,24,64,193),(0.,-1.2,-3.6,-2.,.67,28,72,202),
 (5.,-.8,-4.8,-3.2,.82,36,84,181),(5.,-1.0,-4.5,-3.6,.74,40,73,192),
 (5.,-.55,-4.0,-2.3,.82,20,58,175),(5.,-.85,-3.7,-1.5,.75,24,63,172)]):
  out.append(high('J%02d'%idx,orientation=rot,pre=pre,inward=relief,extra_grip=grip,rate=rate,
       accelerate=at,rise=rise,fade_at=late,soft=0.,raise_mm=2.3 if rot else 1.6,attenuation=.16))
 return out
if __name__=='__main__':
 a=candidates()
 issue('16depth',{f'h3_{i:02}_{j}':setup(i,a[j:j+2]) for i in (0,9) for j in range(0,len(a),2)},
       'H2 crossed 13 deg but missed terminal tolerance. New two-root fixed matrix to reduce residual TCP error, with deeper initial pad pose, earlier radial recovery and changed ramp. Rank by paired E12, then worst progress and peak constraint fraction.')
```

## h4.py

源文件 SHA-256 为 `4c0f364a7801b9e96dd618971e41f55c91035408ba871e36e2516de3cd52bc7f`。

```python
import h2,h3
from high_plan import *
def items():
 a=h2.candidates();b=h3.candidates()
 return [dict(base,backoff=gap,id=f'{tag}u{gap}',unload_begin=when,unload_interval=width)
   for tag,base,when,width in [('H05',a[5],168,85),('J05',b[5],175,75),('J08',b[8],184,68)]
   for gap in [4,8,12]]
def branch(i,seq,**kwargs):
 x=setup(i,seq)
 x.update(worker='unload_run.py',**kwargs);return x
def emit(name,jobs,notes):wave(name,jobs,notes,extra=['revision_run.py','yaw_seed.py','high_run.py'])
if __name__=='__main__':
 a=items()
 emit('17unload',{f'h4_{i:02}_{j}':branch(i,a[j:j+3]) for i in (0,9) for j in (0,3,6)},
 'Late finger unloading using smoothly reduced pull reference before nominal dwell. Same 3.2 Nm paired high roots. Ramp independent leg posture back before any template jump. H05, J05, J08 schedules x 4/8/12 mm. Require original E12; rank by gains then force, TCP fractional peak and smaller retreat.')
```

## high_plan.py

源文件 SHA-256 为 `205f2d2ab4685c4e6e4645118ce449f35f8e2900f079f346bd8353f04ef0518f`。

```python
from frozen import *
def high(id,**kw):
 z=dict(id=id,sense='body5',detect=19,lower=.45,span=1.1,rate=.76,accelerate=53,rise=42,extra_grip=-2.,inward=-1.6,fade_at=158,soft=3.,shorten=True,**whole(-1))
 z.update(kw);return z
def setup(i,items,priority=10):
 pre='wrist03' if i==3 else f'entry{i:02}'
 z=native_spec(i,items,pre,priority=priority)
 z['worker']='high_run.py';return z
def issue(name,tasks,notes):
 wave(name,tasks,notes,extra=['revision_run.py','yaw_seed.py'])
if __name__=='__main__':
 jobs={}
 for i in (0,9):
  for m,items in enumerate([[high('rad16'),high('rad26',inward=-2.6)],
                             [high('yaw5',orientation=5.),high('yaw5hard',orientation=5.,inward=-2.3,extra_grip=-4.)],
                             [high('soft',inward=-1.8,soft=7.,rate=.91,raise_mm=.65),high('brisk',inward=-2.1,rate=1.04,extra_grip=-3.,soft=0.)]]):
   jobs[f'h1_{i:02}_{m}']=setup(i,items)
 issue('14relief',jobs,'Independent high-load mechanism study on D002 high pull15, two old roots, same six bounded laws. React to observed demand, inward radial relief after grip, smooth attenuation at high tangential load, non-extended hold. Large yaw is limited to nominal +5 degrees. Follow with separate tuning if neither reaches E12. No use of prior fresh panel for selection.')
```

## high_video.py

源文件 SHA-256 为 `69fc2677d4f4817716a0daca64a9c96d8961a5df12a4015e7fcbc4ab0e3eeb4f`。

```python
from register import register
jobs={}
base=dict(worker='movie5.py',pair='j09_00:J09',parts=8)
names=[f'highfilm_{n}' for n in range(8)]
for n,k in enumerate(names):jobs[k]=dict(base,part=n,needs=['j09_00'],priority=14)
jobs['highfilm']=dict(base,segments=names,needs=names,priority=8)
register('19video',jobs,[],'Pull15 diagnostic J09 from zero at 3.2 Nm against unchanged K. Use actual motion at original speed. No new dynamics.')
```

## j09.py

源文件 SHA-256 为 `3ff2e69a7b4ec69d81f8c723dd91cdb6779e6e15cd7ea8ed1f9df98902a01155`。

```python
import h3
from h4 import *
J09=h3.candidates()[9]
def job(i,items,pre=None,**kw):
 z=native_spec(i,items,prefix=pre,full=not pre,**kw); z['worker']='high_run.py'
 return z
if __name__=='__main__':
 tasks={f'j09_{i:02}':job(i,[J09]) for i in (0,9,1,10,2,11)}
 for i in (0,9):
  for n,over in enumerate([dict(id='clock',sense='clock'),dict(id='no_leg',pitch=0.,height=0.),
               dict(id='no_wheel',vx=0.,wz=0.),dict(id='arm',pitch=0.,height=0.,vx=0.,wz=0.),
               dict(id='analytic',sense='analytic'),dict(id='none',sense='none')]):
   tasks[f'jcompare{i:02}_{n}']=job(i,[dict(J09,**over)],pre=f'entry{i:02}')
 issue('18j09',tasks,'J09 alone completed both H3 3.2 Nm roots. Full rerun and low/mid preservation across all old pull15 roots. Same contact plan: fixed clock, remove leg posture, remove wheel request, arm only, analytical, no feedback. Independent identity, primary forward not replaced.')
```

## latepush.py

源文件 SHA-256 为 `f860b585bc61f6e759d0c04d3460ca61dffef87c76809dfe9fa4c05da7acbacb`。

```python
from push_locked import z
from wave5 import *
# Same 20-tick extra stable observation requirement used in the earlier pull diagnostic.
tasks={}
for i in (27,31,35,39):
 for label in (('lo','mid','hi') if i==31 else ('hi',)):
  k=f'waitpush{i}_{label}'
  q=native_spec(dict(index=i,load=label),[dict(id='waitK',extra_ticks=20),dict(z,id='waitP0',extra_ticks=20)],full=True)
  q['worker']='revision_run.py'
  tasks[k]=q
wave('31pushpermit',tasks,'Supplemental, not primary. Reuse the fixed 20 extra stable ticks from the first permission check, run both K and P0 with the same fresh image requirement and no E2 input, all four high push roots and both remaining levels of the previously early root. No change to 28push results.',extra=['yaw_seed.py'])
```

## longpull.py

源文件 SHA-256 为 `3fe798692dd0671492d703cd93ee93801ff0b8c6f6222bd1199fd1801cef4747`。

```python
from catch_plan import *
def options():
 raw=plan()['pull15']
 standard=dict(raw,after=25,slope=.0015)
 return [
  dict(raw,id='as_is',after=9999),
  dict(standard,id='limited'),
  dict(standard,id='long',fade_at=225,rate=.90,rise=76,raise_mm=1.75,late_mm=4.),
  dict(standard,id='soft',fade_at=224,rate=.52,rise=92,accelerate=40,soft=3.,raise_mm=1.7,late_mm=6.),
  dict(standard,id='neutral',fade_at=223,rate=.74,rise=85,orientation=0.,pre=-.65,inward=-3.9,raise_mm=1.2,late_mm=4.)]
jobs={}
for i in (3,6):
 for a in options():
  p='wrist03' if i==3 else 'entry06'
  q=native_spec(i,[a],p)
  q['worker']='longpull_run.py'
  jobs[f'long{i:02}_'+a['id']]=q
launch('32long',jobs,'Final bounded 25-degree capability check. Two previously failed development roots, five laws same for both, exact frozen original station. As-is 15 degree wide using native requested 25-degree trajectory. Limited adds only correction rate recovery, long and soft increase radial support through the additional arc plus late tangential relief keyed to the last 112 template ticks; neutral removes horizontal wrist seed. No true load or stage inputs. If no E12, stop exploration.',extra=['high_run.py','revision_run.py','yaw_seed.py','steer_run.py','team_run.py','catch_run.py'])
```

## pilot.py

源文件 SHA-256 为 `d44c9a3abbc99de83ef14f8e6320c682de2110164e083d83c2f61b54852b3f32`。

```python
from register import register
native=['native5_source.py','ctrl5.py','sense.py','body_control.py']
def spec(source,items,**options):
 return dict(worker='native5_run.py',source=source,candidates=items,mode='fork',needs=['body_gate','sense-audit'],require={'sense-audit':'qualified'},**options)
if __name__=='__main__':
 jobs={f'body2_{s}_{m}':dict(worker='body2_run.py',needs=['body_'+s+'_idle']) for s in ('pull','push') for m in ('v08','v10','v12','c08')}
 jobs['body2_gate']=dict(worker='body2_run.py',needs=list(jobs))
 register('03vx',jobs,['body_run.py','body_control.py'],'Separate longitudinal qualification, 2s signed pulses, no previous trial changes.')
 cfg=[dict(id='advance',sense='body5',pace=.54,accelerate=40,rise=52),dict(id='tight',sense='body5',pace=.46,pinch=-3.,jaw=-1.5),dict(id='align',sense='body5',pace=.38,pre=-.46,center=.35,soft=3.)]
 register('04pilot',{'entry05':spec(5,cfg),'entry08':spec(8,cfg),'entry00':spec(0,cfg),'entry06':spec(6,cfg)},native,'Contact diagnosis. Same K prefix up to 10 ticks before phase 3. D004 mixed body5 mean, causal retiming and grip changes. Hold device bounds unchanged. Full E12 or original failure.')
```

## push_diagnostic.py

源文件 SHA-256 为 `830c4f39eec466ef9631db3ebe7fe16a4dfe116008b026a61ede6b15ded8aef8`。

```python
from frozen import *
# Post-hoc push exploration. Never include this family in the three locked panels.
def options():
 for i,(rad,tang,jaw,rate) in enumerate([(-2.,0.,-2.,0.),(-3.,-1.,-2.,.12),(-1.5,.5,-3.,.16),(1.,-.5,-2.,.12)]):
  yield dict(id=f'P{i}',both_sides=True,sense='body5',band=[3.45,7.],when=55,rad=rad,tang=tang,
             jaw=jaw,pace=rate,rise=56,vx=-.008,wz=.0035,pitch=.0012,height=-.0012)
if __name__=='__main__':
 items=list(options())
 tasks={}
 for i in (19,23):
  tasks[f'postpush{i}']=native_spec(dict(index=i,load='hi'),items)
  tasks[f'postpush{i}']['needs'].append(f'phase{i}_hi')
 wave('27postpush',tasks,'Exploratory diagnosis only, after all locked primary observations. Both held K push25 failures show high positive radial deviation at hold. Retain the unmodified push results. Compare signed radial correction and squeeze with measured high demand. No candidate used for regrading.')
```

## push_locked.py

源文件 SHA-256 为 `7e7dd4105510e4c74b5ae1771814893fc1469c653cd504f50bab2713b81823a0`。

```python
from push_diagnostic import options
from frozen import *
z=next(options())
assert z['id']=='P0' and z['pace']==0
if __name__=='__main__':
 tasks={}
 for i in (19,23):
  src=dict(index=i,load='hi')
  tasks[f'pushreplay{i}']=native_spec(src,[z],full=True,priority=8)
  substitutes=[dict(z,id='analytic',sense='analytic'),dict(z,id='clock',sense='clock',clock_force=4.5),
     dict(z,id='arm',height=0.,pitch=0.,vx=0.,wz=0.),dict(z,id='no_leg',height=0.,pitch=0.),
     dict(z,id='no_wheel',vx=0.,wz=0.)]
  tasks[f'pushcut{i}']=native_spec(src,substitutes,f'postpush{i}',priority=11)
 for i in (27,31,35,39):
  for level in ('hi','mid','lo'):
   tasks[f'push{i}_{level}']=native_spec(dict(index=i,load=level),[dict(id='K'),z],full=True)
 wave('28push',tasks,'Supplemental push25 experiment only. Fix the first registered successful method P0, no retiming. Two observed exceptions replayed independently from frame zero and matched ablations. Four disjoint new push25 roots chosen only by the cyclic commanded task, all 3 loads, full independent pair, no substitution into any previous panel. Raw thresholds and earlier permissions retained.')
```

## push_video.py

源文件 SHA-256 为 `f34099acd0c20c88a5e2bcea24d57ce746732ffa3d51b66b6b61cf32a327b298`。

```python
from register import register
jobs={}
base=dict(worker='movie_push.py',pair='pushreplay19:P0',parts=8)
names=[f'pushfilm_{n}' for n in range(8)]
for n,k in enumerate(names):jobs[k]=dict(base,part=n,needs=['pushreplay19'],priority=12)
jobs['pushfilm']=dict(base,segments=names,needs=names,priority=8)
register('29video',jobs,['movie5.py'],'Push25 diagnostic P0 from zero at 3.2 Nm against unchanged K. Use actual motion at original speed. No new dynamics.')
```

## refine.py

源文件 SHA-256 为 `857cda8c8d1b40cf26794469f3a269611875947f5b0351295183a8914f929ef0`。

```python
from catch_plan import *
from register import E
import json
def pick():
 s=json.loads((E/'status.json').read_bytes())
 z=s['results']
 scores=[]
 for i in range(3):
  controls=[z['catch_'+l+'_'+str(i)]['rows'][0] for l in ('lo','mid','hi')]
  eligible=all(r['full'] for r in controls[:2]) and set(controls[2]['violations'])<=set(['TCP']) and not any(r['early'] for r in controls)
  if eligible:scores.append((-sum(r['full'] for r in controls),max(max(r['loaded_peak']/6,r['max_tcp_mm']/5) for r in controls),i))
 print(scores)
 assert sorted(scores)[0][2]==0
 for i in (0,1,2,9,10,11):assert z[f'team{i:02}']['rows'][0]['ikfail']<25
 for l in ('lo','mid','hi'):assert z['stage08_'+l]['rows'][1]['ikfail']<25
if __name__=='__main__':
 pick()
 jobs={}
 for i in (16,20,17,21,18,22,19,23):
  for l in ('lo','mid','hi'):
   n=f'phase{i:02}_{l}'
   jobs[n]=setupcase(dict(index=i,load=l),[dict(id='K'),revision('refined')])
 publish('24refine',jobs,'Independent development panel 3. K and refined from zero on indices 16 through 23. Fixed slew after >=25 consecutive failed solves for pull15, 0.0015 rad per 20 ms on IK correction only. No station fallback. Pull25 and push unchanged. Retain previous panel failures and count earlier change from net force to TCP at stage08_hi. No claim of zero changed violations across all panels.')
```

## startup.py

源文件 SHA-256 为 `4ce5afa03b6557533300d95a7cb913e876d68f766d854b28fa943e99311027b1`。

```python
from register import register
tasks={}
for s in ('pull','push'):
 for variant in ('idle','vx','yaw','height','pitch','combined'):
  name='body_'+s+'_'+variant
  tasks[name]=dict(worker='body_run.py',needs=[] if variant=='idle' else ['body_'+s+'_idle'])
tasks['body_gate']=dict(worker='body_run.py',needs=list(tasks))
register('01body',tasks,['body_control.py'],'No-contact paired wheel, leg, attitude limits; original judge held at station, not E12.')
```

## steer.py

源文件 SHA-256 为 `0f00b62cce61763a015fdbd650905106c35b16515d1a88538ddf4600cbd8fbf6`。

```python
from blend import *
def candidate(id='relay',**kw):
 params=dict(lt=4.,lr=2.5,lz=4.,mt=1.6,mr=2.,mz=3.)
 params.update(kw)
 return tune(id,**params)
def make(i,items,pre=None,**kw):
 s=mix(i,items,pre,**kw);s['worker']='steer_run.py';return s
if __name__=='__main__':
 jobs={}
 for i in (1,10,2,11):
  seq=[candidate(),candidate('wide',lt=5.,lr=3.,lz=4.6,mt=2.2,mr=2.7,mz=3.6),candidate('fast',lt=3.4,lr=2.1,lz=4.5,ramp_l=19,mt=2.2,mr=2.1,mz=3.5,ramp_m=7),candidate('front',lt=4.6,lr=1.7,lz=3.9,mt=2.8,mr=2.,mz=2.3)]
  for j in (0,2):jobs[f'steer{i:02}_{j}']=make(i,seq[j:j+2],f'fill{i:02}')
 launch('19steer',jobs,'Retain slew-limited J09 high response. Use prior five readings at t=12 to detect light motion, prior three readings at t=44 for intermediate motion. Smoothly trim lift and inward relief before the end of the turn. Freeze per-response settings by paired completed outcomes with no original loss, then maximum individual normalized peak and command order.')
```

## team.py

源文件 SHA-256 为 `21930cf77b7bec0b78f4fffff3ce05a494754832a6a6f633356e14263d657cda`。

```python
from steer import *
from register import E
import json
def plan(name='team'):
 v=candidate('wide',lt=5.,lr=3.,lz=4.6,mt=2.2,mr=2.7,mz=3.6)
 u=FROZEN.copy()
 for x in (v,u):
  x.pop('id')
  if name=='clock':x['sense']='clock'
  if name=='analytic':x['sense']='analytic'
  if name in ('arm','no_leg'):x.update(height=0.,pitch=0.)
  if name in ('arm','no_wheel'):x.update(vx=0.,wz=0.)
  if name=='none':x['sense']='none'
 return dict(id=name,pull15=v,pull25=u,push='K')
METHODS=['clock','analytic','arm','no_leg','no_wheel']
def case(i,names,priority=10,**kw):
 z=native_spec(i,[dict(id=n) if n=='K' else plan(n) for n in names],full=True,priority=priority)
 z.update(worker='team_run.py',**kw)
 return z
def seal(name,jobs,notes):
 launch(name,jobs,notes,extra=['steer_run.py'])
if __name__=='__main__':
 jobs={f'team{i:02}':case(i,['team']) for i in [0,9,1,2,10,11]}
 for i in (0,9,1,2,10,11):
  # Preserve identical selection criteria by using the exact same alternatives at each load.
  z=make(i,[dict(plan(m)['pull15'],id=m) for m in [*METHODS,'none']],f'entry{i:02}' if i in (0,9) else f'fill{i:02}',priority=15)
  jobs[f'teamcut{i:02}']=z
 seal('19team',jobs,'Unified command-based policy. Pull15 wide had 4/4 preserved, maximum TCP 4.91 vs 4.96 for front, with high corrections gated out. Pull25 forward is unchanged and reuses its exact 6 full trials. Push retains K. Separate permission diagnostics are not substituted. Verify pull15 from zero on both old roots, plus paired removals. Require >=1 gain, no loss, no new adverse or early permit before disjoint transfer.')
```

## team_video.py

源文件 SHA-256 为 `d367dd1788f945e83a22191467f8ff9837650759b3eb52be478a301db261debc`。

```python
from register import register
jobs={}
base=dict(worker='movie5.py',pair='team09:team',parts=8)
names=[f'teamfilm_{n}' for n in range(8)]
for n,k in enumerate(names):jobs[k]=dict(base,part=n,needs=['team09'],priority=12)
jobs['teamfilm']=dict(base,segments=names,needs=names,priority=8)
register('21video',jobs,[],'Pull15 fixed team from zero at 3.2 Nm against unchanged K. Use actual motion at original speed. No new dynamics.')
```

## third_control.py

源文件 SHA-256 为 `4f3dddf9d0e77927d27a759f675dcaad0c9052696307863af4f8f794fc53fbdc`。

```python
from catch_plan import *
from register import E
if __name__=='__main__':
 jobs={}
 for i in (16,20,17,21):
  for band in ('hi','mid','lo'):
   methods=[]
   for m in METHODS:
    candidate=plan(m)
    candidate['pull15'].update(slope=.0015,after=25,max_xy=0)
    methods.append(candidate)
   k=f'phase{i:02}_{band}'
   x=setupcase(dict(index=i,load=band),methods,priority=14);x['needs'].append(k)
   jobs['cut_'+k]=x
 publish('25ablation',jobs,'Supplemental attribution. All 12 pull pairs of the already frozen third development panel, full from zero, same five substitutions as the previous panel. No further tuning.')
```

## transfer.py

源文件 SHA-256 为 `e9fd66690028cd7bf8ff04f0cb1664ca1998c661579cef0269c74cb834d7328a`。

```python
from team import *
def main():
 s=json.loads((E/'status.json').read_bytes())
 source=json.loads((E.parents[1]/'IROS-D004/execution/panel.json').read_bytes())['K']
 pairs=[]
 for i,k in enumerate(source):
  is15=k['task']=='pull15'
  row=s['results'][(f'team{i:02}' if is15 else f'frozen{i:02}')]['rows'][0]
  assert row['K_trace']==k['trace'] and row['prefix_equal'] and row['from_zero']
  assert row['cfg']==({a:v for a,v in plan().items() if a!='id'} if is15 else plan()['pull25'])
  assert not (k['full'] and not row['full']) and not (row['early'] and not k['early'])
  assert not set(row['violations'])-set(k['violations'])
  pairs.append(row)
 assert sum(x['full'] for x in pairs)>6
 tasks={}
 for i in [8,12,9,13,10,14,11,15]:
  for level in ('hi','mid','lo'):
   name=f'stage{i:02}_{level}'
   src=dict(index=i,load=level)
   tasks[name]=case(src,['K','team'])
   if i%4<2:
    tasks['cut_'+name]=case(src,METHODS,priority=14,needs=[name])
 seal('20transfer',tasks,'Frozen 2nd transfer. Eight more disjoint roots 08 to 15, no instance or load tuning. All runs full. Both methods from frame zero plus five alternatives on each pull case. Compare one preselected command routing unchanged. All failures kept. Push is active-negative control; original permission retained.')
if __name__=='__main__':main()
```

## transfer_video.py

源文件 SHA-256 为 `7e43d4a0987d2b2fe0dc75922c10e96113d207f77afbaa5c9b95704812aeecca`。

```python
from register import register
jobs={}
base=dict(worker='movie_transfer.py',pair='phase16_hi:refined',parts=8)
names=[f'xfilm_{n}' for n in range(8)]
for n,k in enumerate(names):jobs[k]=dict(base,part=n,needs=['phase16_hi'],priority=12)
jobs['xfilm']=dict(base,segments=names,needs=names,priority=8)
register('26video',jobs,['movie5.py'],'Pull15 independent high load from zero at 3.2 Nm against unchanged K. Use actual motion at original speed. No new dynamics.')
```

## video_plan.py

源文件 SHA-256 为 `c156469564291d35e06b34674e47f5437844659631a7f15114feaca33da48c53`。

```python
from register import register
jobs={}
for i in ['05','08']:
 base=dict(worker='movie5.py',pair='frozen'+i+':forward',parts=8)
 names=[f'movie{i}_{n}' for n in range(8)]
 for n,k in enumerate(names):jobs[k]=dict(base,part=n,needs=['frozen'+i],priority=13 if i=='05' else 18)
 jobs['movie'+i]=dict(base,segments=names,needs=names,priority=9)
register('12movies',jobs,[],'Full recorded D002 and frozen D005 matched motion; 25 fps, wall-time equivalent, no integration or additional score. Stop left at its true failure. Same external camera and local view.')
```

## w06.py

源文件 SHA-256 为 `385df9bd0ab9b683f28bc4b55eb48cd2d94105ab053c472952c122eeb39a0b42`。

```python
from wave5 import *
base=dict(sense='body5',pace=.46,pinch=-3.,jaw=-1.5)
def controls():
 return [dict(id='joint',**base,**whole(-1)), dict(id='no_legs',**base,vx=.008,wz=-.004),
         dict(id='no_wheels',**base,height=-.0015,pitch=.0015),dict(id='clock',**dict(base,sense='clock'),**whole(-1)),
         dict(id='analytic',**dict(base,sense='analytic'),**whole(-1))]
if __name__=='__main__':
 jobs={'entry09':native_spec(9,[dict(id='tight',**base),dict(id='joint',**base,**whole(-1))],classic=True)}
 for i in [5,8]:
  for n,arm in enumerate(controls()):
   k=f'joint{i:02}_{n}'
   jobs[k]=native_spec(i,[arm],None if n==0 else f'entry{i:02}',full=n==0,classic=True)
 for i in [0,3,6]:
  jobs[f'squeeze{i:02}']=native_spec(i,[dict(id='hard',sense='body5',pinch=-5.,pace=.38,soft=6.),dict(id='gentle',sense='body5',pinch=-4.,pace=.55,soft=9.,pre=-.50)],f'entry{i:02}' if i!=3 else 'wrist03',classic=True)
 wave('06attribution',jobs,'Independent frame zero for both middle pull25 roots using positive travel. Same-root no-posture, no-wheels, clock with constant 2.2N at trigger, analytic. Additional high preload and early delay cases.',classic=True)
```

## w07.py

源文件 SHA-256 为 `532ff00c60d79a69e3bf5de9e3a77c680c643441f56958d7f502d19bab24d720`。

```python
from wave5 import *
def method(id='adapt',**kw):
 # Rate, contact and platform change only in the observed middle force band.
 c=dict(id=id,sense='body5',band=[1.1,3.35],when=55,pace=.52,rise=45,jaw=-4.5,**whole(-1))
 c.update(kw);return c
def generate():
 jobs={}
 for i in [5,8]:
  for label,variants in [
    ('a',[method(),method('quick',pace=.76,jaw=-6.)]),
    ('b',[method('slight',pace=.39,jaw=-3.),method('level',height=.0015,pitch=.0015)]),
    ('c',[method('lateral',rad=1.1,pace=.6),method('reverse',rad=-1.1,pace=.6)]),
    ('d',[method('forward',tang=1.,pace=.65),method('reverse',tang=-1.,pace=.65)])]:
   jobs[f'select{i:02}_{label}']=native_spec(i,variants,f'entry{i:02}')
 return jobs
if __name__=='__main__':
 wave('07select',generate(),'Middle load band from prior six tangential force estimates, neural weights frozen. Original contact prefix. Constant decision time 55, bounded allocation. Compare regular, increased/decreased pressure and rate, opposite radial and tangential actions. Select by recovered full pairs, then smaller peak fraction; no per-root selection.')
```

## w11.py

源文件 SHA-256 为 `cee2b57463b8555c36f795dd8f82bf89a3a6f2ea77f836fad1b933d5b9bcdc29`。

```python
from frozen import *
jobs={}
for i in (8,5,6,7):
 z=native_spec(i,[dict(FROZEN,id='extra',extra_ticks=20)],full=True,priority=9)
 z['worker']='revision_run.py';jobs[f'dwell{i:02}']=z
for i in (0,3,6,9):
 z=native_spec(i,[dict(id=name,orientation=angle,soft=4.,pinch=-3.,sense='body5',pace=.35,accelerate=65) for name,angle in [('u10',-10.),('u20',-20.),('v5',5.)]],'wrist03' if i==3 else f'entry{i:02}',priority=11)
 z['worker']='revision_run.py';jobs[f'orient{i:02}']=z
wave('11diagnostics',jobs,'Separate mechanism probes, not eligible for replacing the locked independent-development candidate. Add 20 consecutive stationary onboard ticks to the pre-existing 51 and preserve fresh image checks. Full 08, other 25deg middle, and the same 08 root at low/high. Independently rebuild nominal wrist yaw IK with tool center compensation and bounded timing at high load.',extra=['yaw_seed.py'])
```

## w13.py

源文件 SHA-256 为 `00109f85cbd82458638336d1aaf3a7f33a58f25f65e1d39909fa7a5cedbfa83b`。

```python
from frozen import *
from register import E
# Fill missing comparisons. Reuse already measured old time and middle source diagnostics.
jobs={}
for i in (0,1,2,3,4,6,7,9,10,11):
 hi=i in (0,3,6,9)
 prefix='wrist03' if i==3 else f'entry{i:02}' if hi else None
 candidates=[a for a in ablations() if a['id']=='analytic' or (a['id']=='clock' and not hi) or (i in (2,11) and a['id'] in ('no_leg','no_wheel','arm'))]
 jobs[f'fill{i:02}']=native_spec(i,candidates,prefix,priority=16)
wave('13oldablation',jobs,'Complete the all-load fixed-time and analytical comparisons using already recorded time00, time03, time06, time09 and ab05/08. Finish all four active middle root body removals. Any non-trigger ground comparison reuses identical K if component removal can have no effect. No target or model changes.')
```

## wave5.py

源文件 SHA-256 为 `edf306d14f323202aaac8e09ef6ead4814e13a248832a38109226fa5cb85dc85`。

```python
from pilot import *
def native_spec(i,items,prefix=None,full=False,classic=False,**kw):
 x=spec(i,items,**kw);x['needs']+=['body2_gate'];x['require']['body2_gate']='qualified'
 if full:x['mode']='full'
 if prefix:
  x.update(prefix_from=prefix,worker='native5_resume.py')
  x['needs'].append(prefix)
 if not classic:x['worker']='flex_run.py'
 return x
def wave(tag,jobs,notes,classic=False,extra=()):
 register(tag,jobs,native+['native5_run.py','native5_resume.py']+([] if classic else ['flex.py'])+list(extra),notes)
def whole(sign=1):return dict(vx=-.008*sign,wz=.004*sign,height=.0015*sign,pitch=-.0015*sign)
if __name__=='__main__':
 jobs={}
 for i in [5,8,0,6]:
  head=f'entry{i:02}'
  cfg=dict(sense='body5',pace=.46,pinch=-3.,jaw=-1.5)
  jobs[f'whole{i:02}']=native_spec(i,[dict(id='tplus',**cfg,**whole()),dict(id='tminus',**cfg,**whole(-1))],head,classic=True)
 for i in [5,8]:
  jobs[f'arm{i:02}']=native_spec(i,[dict(id='tight',sense='body5',pace=.46,pinch=-3.,jaw=-1.5)],full=True,classic=True)
 for i in [0,3,6,9]:
  pre=f'entry{i:02}' if i!=3 else None
  jobs[f'wrist{i:02}']=native_spec(i,[dict(id='minus',yaw=-3.,pinch=-2.,soft=4.),dict(id='plus',yaw=3.,pinch=-2.,soft=4.)],pre,classic=True)
 wave('05whole',jobs,'First qualification of actual combined control. Sign-paired medium and high rolling/posture plus arm trials, independent full arm rerun on both medium 25. Wrist yaw signs on all high resistance. Original judge. Fresh candidates frozen later.',classic=True)
```
