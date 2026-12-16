"""Independent force-proxy replay and external torque experiments. Frozen gate and old outputs are read-only."""
import gate,closing as c
from opening import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from p90 import ramp
DEST=ROOT/'dynamic_close'
NAMES=['fresh60_'+str(i) for i in (721,722,725,726,727,728)]
START=10500
CUT=12500
RAMP=125
LOADS={'replay':0.,'light':.6,'moderate':1.2,'heavy':2.4}
DT=.002
def shock(level,k):
    if k<START or k>=CUT:return 0.
    return level*min(1.,(k+1-START)/RAMP)
class Plant:
    """Only this wrapper knows when or how much torque is applied."""
    def __init__(self,level):
        self.level=level;self.torques=[];self.marks={}
    def advance(self,m,d,k,stream):
        assert not d.qfrc_applied[-1] and not np.any(d.xfrc_applied)
        if k in (0,START,CUT):
            self.marks[k]=dict(integration=sha(state(m,d).tobytes()),prefix=stream.hexdigest())
        ext=shock(self.level,k)
        self.torques.append(ext)
        d.qfrc_applied[-1]=ext
        try:mj.mj_step(m,d)
        finally:d.qfrc_applied[-1]=0.
def choice(k):
    s=read(P('signals')/(k+'.json'))
    a=np.array(s['samples'])[6:20]
    assert len(a)==14 and np.all(np.diff(a[:,0])==10)
    # Delayed dynamics residual in tokens. No contact truth is passed to the threshold.
    return gate.choose(a[:,16:19])
def make(prefix,mode,opt,plant,alter=None):
    def rebuild(p):
        z=gate.distal.fresh(p,opt)
        z[4]['retreat_distance_m']=.100
        return z
    src=inspect.getsource(c.simulate)
    speed="speed=opt['speed']*min(1.,elapsed/1.5)"
    assert src.count(speed)==src.count('mj.mj_step(m,d)')==1
    src=src.replace(speed,speed+"*(1-opt['brake']*ramp((2.5-theta)/2.3))")
    src=src.replace('mj.mj_step(m,d)','advance_plant(m,d,step,stream)')
    scope=dict(c.__dict__,restore=rebuild,advance_plant=plant.advance)
    if alter:src,scope=alter(src,scope)
    exec(compile(src,'<dynamic-closure>','exec'),scope)
    return scope['simulate'](prefix,mode,opt)
def run(task):
    k,tag,level,inputs_sha=task
    p=DEST/(k+'_'+tag+'.json')
    if p.exists():
        r=read(p)
        assert r['inputs_sha']==inputs_sha and r['level']==level
        if r['array']:assert sha((DEST/r['array']).read_bytes())==r['array_sha']
        return r
    pre=read(OUT/(k+'_open.json'))
    assert verify()==pre['source_build']
    opt,signal=choice(k)
    parent=read(OUT/(k+'_gate_return.json'))
    assert opt==parent['opt'] and pre['integration_sha']==parent['integration_sha']
    t=time.monotonic()
    plant=Plant(level)
    r,x,y=make(pre,'return',opt,plant)
    z=np.asarray(plant.torques)
    assert len(z)==len(x)
    if tag=='replay':
        b=OUT/parent['array']
        assert sha(b.read_bytes())==parent['array_sha'] and r['suffix_sha']==parent['suffix_sha']
        with np.load(b,allow_pickle=False) as f:
            assert np.array_equal(f['dense'],x) and np.array_equal(f['film'],y)
        assert all(r[j]==parent[j] for j in ('steps','strict','full','contact_work_J','end_deg'))
        file=h=None
    else:
        ref=read(DEST/(k+'_replay.json'))
        assert all(plant.marks[j]==ref['marks'][str(j)] for j in (0,START))
        assert np.count_nonzero(z)>0 and len(z)>START and np.max(z)<=level
        f=p.with_suffix('.npz')
        h=store(f,dense=x,film=y,external_Nm=z)
        file=f.name
    r.update(case=k,level=level,tag=tag,mean_dynamics_X_N=signal,reference=k+'_gate_return.json',
        same_as_reference=r['suffix_sha']==parent['suffix_sha'],array=file,array_sha=h,
        inputs_sha=inputs_sha,at=now(),wall_s=time.monotonic()-t,marks=plant.marks,
        max_external_Nm=float(np.max(z)),impulse_Nms=float(z.sum()*DT),survived_cut=len(z)>CUT,
        cut300=bool(len(z)>=CUT+150 and x[CUT+149,0]==0))
    put(p,r)
    print(now(),k,tag,r['full'],r['strict'],r['reason'],round(r['end_deg'],3),round(r['peak_N'],3),r['steps'],flush=True)
    return r
def execute():
    DEST.mkdir(exist_ok=True)
    assert read('fresh.done.json')['held']==len(NAMES)
    hashes={k:sha((ROOT/'src'/k).read_bytes()) for k in ('opening.py','closing.py','tail.py','probe.py','distal.py','gate.py','dynamic.py')}
    plan=dict(keys=NAMES,levels=LOADS,columns=c.COLS,dt=DT,start=START,cut=CUT,ramp=RAMP,
        files=hashes,signal_hashes={k:sha((ROOT/'signals'/(k+'.json')).read_bytes())for k in NAMES},
        description='Fixed 6 loaded turning points. Delayed 20 ms dynamic proxy, static replay, then positive resisting torque at 21s ramping for 250 ms, removed abruptly at 25s. No policy access to load settings.')
    dst=DEST/'plan.json'
    if dst.exists():assert read(dst)==plan
    else:put(dst,plan)
    token=sha(dst.read_bytes())
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag,level in LOADS.items():
            stages=[pool.submit(run,(k,tag,level,token))for k in NAMES]
            rows=[f.result()for f in as_completed(stages)]
            put(DEST/(tag+'.verified.json'),dict(n=len(rows),full=sum(r['full']for r in rows),
                strict=sum(r['strict']for r in rows),reached=sum(r['survived_cut']for r in rows),at=now()))
    put(DEST/'done.json',dict(n=len(NAMES)*len(LOADS),at=now()))
if __name__=='__main__':
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute()
