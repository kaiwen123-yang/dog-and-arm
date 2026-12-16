"""P6 uninterrupted prefix up to the first decision after the loaded HOLD."""
import os,sys,hashlib,json,inspect,time,fcntl
from pathlib import Path as P
from unittest.mock import patch
import numpy as np
import mujoco as mj
ROOT=P.cwd()
assert ROOT==P('/root/autodl-tmp/iros-close-20261216') and __debug__
SRC=ROOT.parent/'iros-factor-20261216'
sys.path.insert(0,str(SRC/'src'))
import engine,high92
from midarc import MidArc
from engine import pilot
OUT=ROOT/'evidence'
p6=pilot.configure(SRC/'shadow')
NativeArm=p6.Arm
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(P(p).read_bytes())
def now():return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def encode(o):return (json.dumps(o,default=plain,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
def put(p,o):
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(encode(o))
    tmp.replace(p)
def store(p,**kw):
    tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**kw)
    assert tmp.stat().st_size<20_000_000
    tmp.replace(p)
    return sha(p.read_bytes())
def state(m,d):
    mask=mj.mjtState.mjSTATE_INTEGRATION
    x=np.zeros(mj.mj_stateSize(m,mask))
    mj.mj_getState(m,d,x,mask)
    return x
def build(c,goal):
    e=c['env']
    cfg=p6.settings('mobile' if c['task']=='pull60' else 'push',1)
    cfg['perturbation']={k:e[k] for k in ('dx','dy','wheel_mu','finger_mu')}
    cfg['perturbation']['yaw']=e['yaw_deg']
    cfg['target_angle_deg']=goal
    m=p6.build(cfg)
    leaf=m.body('door_single_leaf').id
    if e['mass_scale']!=1.:
        m.body_mass[leaf]*=e['mass_scale']
        m.body_inertia[leaf]*=e['mass_scale']
        mj.mj_setConst(m,mj.MjData(m))
    m.dof_frictionloss[-1]=e['friction_Nm']
    m.dof_damping[-1]=e['damping_Nms']
    assert m.opt.timestep==.002 and m.nq==32 and m.nv==31
    assert m.joint('door_single_hinge').id not in m.actuator_trnid[:,0]
    return cfg,m
def verify():
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert os.environ['OPENBLAS_NUM_THREADS']=='1'
    z=read(SRC/'delivery/middle.plan.json')
    for k,h in z['sources'].items():assert sha((SRC/k).read_bytes())==h,k
    for line in (SRC/'sources.sha256').read_text().splitlines():
        h,p=line.split(None,1)
        assert sha((SRC/'shadow'/p).read_bytes())==h
    return z['build']
def inputs():
    scene={}
    for slot in (40,90,92,93,403,411,510):
        name='mid04-pull60-%d-%s-quiet-p6'%(slot,'nominal' if slot==40 else 'both')
        case=read(SRC/'receipts'/(name+'.json'))['case']
        scene['pull60_'+str(slot)]=dict(c=case,goal=60,source=name)
    for goal in (15,30,45):
        a=scene['pull60_40']
        scene['pull%d_40'%goal]=dict(c=dict(a['c'],length=-.001*goal),goal=goal,source=None)
    for goal in (15,25):
        a=scene['pull60_40']['c']
        scene['push%d_40'%goal]=dict(c=dict(a,task='push25',length=.035*goal/25.,opts={},adjust={},release={}),
                                   goal=goal,source=None)
    return scene
class Forked(BaseException):pass
class Fork(MidArc):
    def goal(self,phase,xy,yaw,theta,goal):
        if phase=='release':
            f=inspect.currentframe().f_back.f_locals
            assert f['integrator'] is self and f['new_phase'] and f['events'][-1]['phase']=='hold'
            m,d,arm,drive=(f[k] for k in ('model','d','arm','drive'))
            assert self.k==f['step'] and self.max_abs==0 and not any(d.warning.number)
            assert abs(d.time-self.k*.002)<1e-7 and not np.any(d.qfrc_applied)
            assert f['peak_grip']<=.005 and self.peak_loaded<=6 and f['c'].both
            vals=state(m,d)
            self.cursor=dict(steps=self.k,time=d.time,angle_deg=np.rad2deg(d.qpos[-1]),
                grip_width_mm=1000*(d.qpos[29]-d.qpos[30]),net_N=f['door_load'],both=bool(f['c'].both),
                finger_N=f['c'].finger_normal,initial=f['initial_q'],ref_xy=xy,ref_yaw=yaw,
                parking=f['parking'],parking_yaw=f['yaw'],effective=theta,raw=f['raw'],
                integration_sha=sha(vals.tobytes()),prefix_sha=self.stream.hexdigest(),
                grasp_prefix=self.prefix,opening=self.start,open_steps=self.sum_steps,both_steps=self.both,
                peak_N=self.peak_loaded,max_gap_mm=f['peak_grip']*1000,
                arm_margin_rad=float(np.min(f['arm_min_margin'])),events=f['events'],
                closed_width=arm.cfg['closed_command_width_m'],reference_mm=self.refpoint*1000,
                motion_v=self.last_v,feed_v=self.vff,
                arm={k:getattr(arm,k) for k in ('home','home_width','command','width','phase','time','seed','position','rotation','angle_deg','raw_angle_deg')},
                drive={k:getattr(drive,k) for k in ('leg_rest','leg_yaw_gain','leg_yaw','mode','yaw_integral','last_speed','last_turn',
                    'effective_yaw_request','aligned','arrived','correct_longitudinal','correct_heading')},
                sat=f['sat_time'],unloaded=f['unloaded'],lost=f['lost'],sliding=f['sliding'])
            self.arrays=dict(integration=vals,bias=d.qfrc_bias.copy(),body_map=self.gain,
                film=np.asarray(self.track,dtype='<f4'),contact=np.asarray(self.dense,dtype='<f4'),
                door=np.asarray(self.door,dtype='<f8'))
            raise Forked
        return super().goal(phase,xy,yaw,theta,goal)
def execute(name):
    path=OUT/(name+'_open.json')
    entry=inputs()[name];c=entry['c'];goal=entry['goal']
    assert verify()==read('freeze.json')['source_build']
    assert sha(P(__file__).read_bytes())==read('freeze.json')['prefix_sha']
    if path.exists():
        row=read(path)
        assert row['entry']==entry and sha((OUT/row['array']).read_bytes())==row['array_sha']
        return row
    old=p6.settings
    high92.precheck=verify
    high92.boot(Fork)
    def settings(stage,case):
        cfg=old('mobile' if c['task']=='pull60' else 'push',case)
        cfg['target_angle_deg']=goal
        return cfg
    drv=Fork(c)
    start=time.monotonic()
    with patch.object(pilot,'Driver',lambda _:drv),patch.object(pilot,'torque',engine.external),patch.object(p6,'settings',settings):
        try:v=pilot.evaluate(SRC/'shadow',c)
        except Forked:
            row=dict(ready=drv.cursor['arm_margin_rad']>=0,**drv.cursor)
            arrays=drv.arrays
            if entry['source']:
                r=read(SRC/'receipts'/(entry['source']+'.json'))
                assert r['opening']==drv.start and r['prefix']==drv.prefix and r['open_steps']==drv.sum_steps
                assert r['contact_trace_sha']==sha(arrays['contact'].tobytes())
                row['archived_open_matches']=True
        else:
            row=dict(ready=False,failure=v['failure'],events=v['events'],steps=drv.k,angle_deg=v['door_deg'])
            arrays=dict(film=np.asarray(drv.track,dtype='<f4'),contact=np.asarray(drv.dense,dtype='<f4'),
                        door=np.asarray(drv.door,dtype='<f8'))
    npz=OUT/(name+'_open.npz')
    row.update(entry=entry,at=now(),case=name,array=npz.name,array_sha=store(npz,**arrays),
               wall_s=round(time.monotonic()-start,2),mujoco=mj.__version__,source_build=verify(),
               code_sha=sha(P(__file__).read_bytes()))
    put(path,row)
    return row
def worker(name):
    r=execute(name)
    print(now(),name,r['ready'],r['angle_deg'],r.get('failure'),flush=True)
    return r['ready']
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with P('prefix.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=inputs()
        frozen=dict(prefix_sha=sha(P(__file__).read_bytes()),source_build=verify(),cases=plan)
        if P('freeze.json').exists():assert read('freeze.json')==frozen
        else:put(P('freeze.json'),frozen)
        order=['pull15_40','pull30_40','push25_40','pull60_40','pull60_90']
        order+=[k for k in plan if k not in order]
        with ProcessPoolExecutor(max_workers=5,max_tasks_per_child=1) as pool:
            ran=list(pool.map(worker,order))
        put(P('opening.done.json'),dict(at=now(),count=len(ran),ready=sum(ran)))
