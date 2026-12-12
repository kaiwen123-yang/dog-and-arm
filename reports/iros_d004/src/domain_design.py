"""Offline proposal only. No simulator, training, queue, hardware call or blind identities.
The CSV describes factors to implement in a new simulation study. It does not define a controller.
"""
import hashlib,random,csv,json,itertools,collections,math,sys,io
from pathlib import Path
D=Path(__file__).resolve().parent
SEED=12122026
TASKS=('pull15','pull25','push15','push25')
LOADS=('low','mid','high')
ARM=('reference','low_carry','high_carry','outboard_pregrasp','inboard_pregrasp','wrist_lead','elbow_first','measured_reapproach')
NEW=('low_outboard_brake','high_inboard_ramp')
BASE=('settled','approach_brake','turn_settle','move_then_brace')
BANDS=((.1,.6),(1.15,1.95),(2.6,3.2))
# Exactly one copy per family before crossing load and motion.
RANGES={
 'handle_height_mm':(-20,20),'hinge_xy_x_mm':(-10,10),'hinge_xy_y_mm':(-10,10),
 'radius_scale':(.97,1.03),'door_inertia_scale':(.9,1.1),'damping_Nms_rad':(.21,.39),
 'pad_friction_scale':(.85,1.15),'wheel_friction_scale':(.8,1.2),
 'servo_bandwidth_scale':(.9,1.1),'arm_inertia_scale':(.95,1.05),'depth_bias_mm':(-2,2),
 'depth_occlusion_fraction':(0,.12),'gyro_bias_deg_s':(-.2,.2),'camera_tilt_bias_deg':(-.4,.4),
 'arm_delay_substeps':(0,6),'image_delay_frames':(0,1),'wheel_scale':(.98,1.02),
 'arm_rate_scale':(.85,1.10),'carry_scale':(.7,1.),'accel_scale':(.8,1.1)}
def seed(*parts):
 return int(hashlib.sha256('|'.join(map(str,(SEED,*parts))).encode()).hexdigest()[:15],16)
def draw(split,task,n):
 r=random.Random(seed(split,task))
 # stratify continuous parameters marginally within split and task
 values={}
 for name,(lo,hi) in RANGES.items():
  seq=[lo+(hi-lo)*(i+r.random())/n for i in range(n)]
  if name.endswith(('_frames','_substeps')):seq=[min(hi,int((x-lo)/(hi-lo)*(hi+1))) for x in seq]
  r.shuffle(seq);values[name]=seq
 base=list(BASE);r.shuffle(base)
 for j in range(n):
  params={k:round(v[j],6) for k,v in values.items()}
  reference=params.copy()
  domain='within';root=f'{split}_{task}_{j:02}'
  if split=='shift_dev':
   domain=('geometry','sensing','actuation','joint_shift')[j//2]
   sign=1 if j%2 else -1
   if domain in ('geometry','joint_shift'):params.update(handle_height_mm=sign*30,radius_scale=round(1+sign*.05,2))
   if domain in ('sensing','joint_shift'):params.update(image_delay_frames=2,depth_bias_mm=sign*3)
   if domain in ('actuation','joint_shift'):params.update(arm_delay_substeps=9,servo_bandwidth_scale=round(1+sign*.15,2))
  bmode=base[j%4] if n>=4 else BASE[(2*(split=='dev')+j+TASKS.index(task))%4]
  for load,(lo,hi) in zip(LOADS,BANDS):
   friction=round(r.uniform(lo,hi),6)
   variants=[('within',reference),(domain,params)] if split=='shift_dev' else [('within',params)]
   for change,actual in variants:
    for motion in ('reference','wrist_lead',*NEW) if split=='shift_dev' else ARM:
     yield dict(status='proposal_no_dispatch',split=split,root=root,task=task,environment_seed=seed(root),noise_seed=seed('observed',root),shift=change,base_profile=bmode,load=load,frictionloss_Nm=friction,arm_profile=motion,**actual)
def generate():
 return [v for split,n in [('train',8),('calibration',2),('dev',2),('shift_dev',8)] for t in TASKS for v in draw(split,t,n)]
def check(items):
 membership=collections.defaultdict(set);strata=collections.Counter();keys=set()
 for v in items:
  group=v['split'];m=v['arm_profile'];root=v['root'];load=v['load'];key=(root,load,m,v['shift'])
  assert group in ('train','calibration','dev','shift_dev') and key not in keys
  assert v['task'] in TASKS and v['base_profile'] in BASE
  assert m in (('reference','wrist_lead',*NEW) if group=='shift_dev' else ARM)
  assert v['status']=='proposal_no_dispatch'
  keys.add(key);strata[group]+=1
  membership[root].add(tuple(v[k] for k in v if k not in ('arm_profile','load','frictionloss_Nm','shift',*RANGES.keys())))
  for name,(lo,hi) in RANGES.items():
   if v['shift']=='within':assert lo<=v[name]<=hi
  a,b=BANDS[LOADS.index(load)];assert a<=v['frictionloss_Nm']<=b
 assert all(len(t)==1 for t in membership.values()) and len(membership)==80
 assert strata=={'train':768,'calibration':192,'dev':192,'shift_dev':768}
 assert len({v['environment_seed'] for v in items})==80 and len({v['noise_seed'] for v in items})==80
 for root in membership:
  z=[v for v in items if v['root']==root]
  for load in LOADS:
   a=[v for v in z if v['load']==load]
   assert len(a)==8
   assert len({v['shift'] for v in a})==(2 if root.startswith('shift_dev_') else 1)
   for change in {v['shift'] for v in a}:
    assert len({tuple(v[k] for k in RANGES) for v in a if v['shift']==change})==1
   assert len(set(v['frictionloss_Nm'] for v in a))==1
 for t in TASKS:
  assert all(sum(v['task']==t and v['split']=='train' and v['base_profile']==p for v in items)==48 for p in BASE)
 return dict(proposal_only=True,dispatch=False,physics_steps=0,training_updates=0,seed=SEED,counts=dict(strata),roots=len(membership),domains=RANGES,arm=ARM,shift_arm=NEW,base=BASE)
if __name__=='__main__':
 rows=generate();assert rows==generate()
 info=check(rows)
 buff=io.StringIO()
 w=csv.DictWriter(buff,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows)
 data=buff.getvalue().encode('utf8')
 info['sha256']=hashlib.sha256(data).hexdigest()
 (D/'domain_design.csv').write_bytes(data)
 (D/'domain_design.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 print(info['counts'],info['roots'],info['sha256'])
