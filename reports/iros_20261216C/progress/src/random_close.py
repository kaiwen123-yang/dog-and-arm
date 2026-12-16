"""Random load suffixes on exact held states. Reader uses immutable prior roots. Writes confined to this experiment."""
import os,sys,math,fcntl,random,time,shutil,json
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor
HERE=P.cwd()
assert HERE==P('/root/autodl-tmp/iros-progress-20261216')
PRIOR=HERE.parent/'iros-close-20261216'
sys.path.insert(0,str(PRIOR/'src'))
os.chdir(PRIOR)
import dynamic as sim,soften as st
from opening import read,put,store,sha,state,verify,np,mj,now,OUT
from p90 import ramp
DEST=HERE/'extra/closing'
NAMES=(727,721,725,728,722,726)
TYPES=['none','rise','reverse','assist','late','double','sharp','sustained','ripple']
class Monitor(st.Compliance):
    def __init__(self,law,cal):
        super().__init__()
        self.law=law; self.cal=cal
        self.rng=np.random.default_rng(cal['seed']);self.delay=[];self.prev=None
        self.rate=0.;self.ema=0.
    def scale(self,angle,ref):
        if self.law=='clean':return super().scale(angle,ref)
        if not self.count or self.count%10:return self.speed_scale
        cal=self.cal
        self.delay.append(self.measurement.value()+self.rng.normal(0.,cal['sd'],3)+[cal['bias'],0.,0.])
        f=self.delay[max(0,len(self.delay)-cal['delay']-1)]
        a=math.radians(angle)
        rx=-.095*math.cos(a)-.724*math.sin(a)
        ry=-.095*math.sin(a)+.724*math.cos(a)
        load=float((-ry*f[0]+rx*f[1])/math.hypot(rx,ry))
        lag=angle-ref
        self.ema+=.48*(load-self.ema)
        if self.prev is not None:self.rate+=.25*((angle-self.prev)/.02-self.rate)
        self.prev=angle
        if self.law=='soft':
            goal=1.-.78*ramp((load-2.15)/1.15)*ramp((lag-.080)/.08)*ramp((angle-2.)/2.)
        elif self.law=='predict':
            # Estimate the progress error over the next short window. Slow the reference
            # under resisting torque. If the door is running away let the arm catch up.
            window=ramp((angle-1.5)/2.)
            missing=lag+.065*(self.rate+1.8)
            pressure=ramp((self.ema-1.78)/1.22)*ramp((missing-.065)/.14)
            danger=ramp((np.linalg.norm(f)-3.7)/1.30)*ramp((lag-.03)/.14)
            follow=ramp((-self.rate-1.95)/1.5)*ramp((.10-lag)/.17)
            goal=1.+window*(.75*follow-.91*max(pressure,danger)*(1.-follow))
        else:goal=1.
        self.speed_scale+=np.clip(goal-self.speed_scale,-.40,.095)
        self.records.append([self.count,load,lag,self.speed_scale,*f])
        return self.speed_scale
def waveform(a,k):
    t=k-a['start']
    if t<0 or t>=a['n']:return 0.
    dur=a['n'];g=min(1.,(t+1)/a['ramp'])
    if a['kind']=='double' and .30*dur<=t<.61*dur:return 0.
    if a['kind']=='reverse' and t>=a['turn']:g*=-.85
    if a['kind']=='ripple':g*=.68+.32*math.cos(t*.002*a['omega'])
    return a['mag']*g
class Plant:
    def __init__(self,spec):
        self.a=spec;self.marks={};self.trace=[]
    def advance(self,m,d,k,stream):
        assert not d.qfrc_applied[-1] and not np.any(d.xfrc_applied)
        if k in [0,self.a['start'],self.a['start']+self.a['n']]:
            self.marks[str(k)]=[sha(state(m,d).tobytes()),stream.hexdigest()]
        u=waveform(self.a,k)
        self.trace.append(u);d.qfrc_applied[-1]=u
        try:mj.mj_step(m,d)
        finally:d.qfrc_applied[-1]=0.
def plan():
    rng=random.Random(1216202607)
    jobs=[]
    heavy=dict(kind='pin',start=10500,n=2000,ramp=125,mag=2.4)
    blocks=[[dict(root=727,law=law,wave=heavy,cal=dict(seed=0,delay=0,bias=0.,sd=0.))for law in ['fixed','clean']]]
    for typ in TYPES:
        block=[]
        for i in NAMES:
            u=lambda x,y:round(rng.uniform(x,y),7)
            start=rng.randint(2500,11000)if typ!='late'else rng.randint(12100,14200)
            n=rng.randint(680,2300)
            mag=u(.44,2.62)
            if typ=='none':mag=0.
            if typ=='assist':mag=-u(.6,1.93)
            if typ=='sustained':n=rng.randint(2800,4050);mag=u(1.9,2.85)
            if typ=='sharp':mag=u(1.91,2.72)
            if typ=='late':n=min(n,15750-start)
            wave=dict(kind=typ,start=start,n=n,ramp=rng.randint(8,27) if typ=='sharp'else rng.randint(45,195),
                      mag=mag,turn=int(n*u(.34,.63)),omega=u(4.,11.))
            cal=dict(seed=rng.randrange(1000000,2000000),delay=rng.randrange(4),bias=u(-.11,.11),sd=u(.03,.095))
            block.extend(dict(root=i,law=l,wave=wave,cal=cal)for l in ('fixed','soft','predict'))
        rng.shuffle(block);blocks.append(block)
    hashes={k:sha((PRIOR/'src'/k).read_bytes())for k in ['dynamic.py','soften.py','opening.py','closing.py','tail.py','distal.py','gate.py','probe.py']}
    return dict(blocks=blocks,source=sha((HERE/'src/random_close.py').read_bytes()),hashes=hashes,
         initial={str(n):[sha((OUT/f'fresh60_{n}_open.json').read_bytes()),sha((PRIOR/f'signals/fresh60_{n}.json').read_bytes())]for n in NAMES},
         columns=sim.c.COLS,actors='k_completed projected_N lag_deg speed_scale dynX dynY dynZ')
def run(job):
    name='fresh60_'+str(job['root']);law=job['law'];typ=job['wave']['kind']
    p=DEST/f"{name}_{typ}_{law}.json"
    if p.exists():
        a=read(p)
        assert a['job']==job and a['plan']==stamp and a['array_sha']==sha((DEST/a['array']).read_bytes())
        return a
    pre=read(OUT/(name+'_open.json'));assert verify()==pre['source_build']
    opt,signal=sim.choice(name)
    actor=Monitor(law,job['cal']);plant=Plant(job['wave'])
    r,x,y=sim.make(pre,'return',opt,plant,lambda src,scope:st.follow(src,scope,actor))
    z=np.array(plant.trace,dtype='<f8')
    o=np.asarray(actor.records,dtype='<f8').reshape(-1,7)
    assert len(x)==len(z)==actor.count and np.isfinite(o).all() and np.array_equal(o[:,0],np.arange(10,len(o)*10+1,10))
    assert r['integration_sha']==pre['integration_sha']
    if typ=='pin':
        base=read(PRIOR/'dynamic_close'/(name+('_heavy'if law=='fixed'else'_soften_heavy')+'.json'))
        assert r['suffix_sha']==base['suffix_sha'] and r['strict']==base['strict']
    if typ=='none'and law=='fixed':assert r['suffix_sha']==read(OUT/(name+'_gate_return.json'))['suffix_sha']
    h=store(p.with_suffix('.npz'),dense=x,film=y,external_Nm=z,observer=o)
    a=np.flatnonzero(o[:,3]!=1.)
    r.update(job=job,array=p.stem+'.npz',array_sha=h,plan=stamp,at=now(),mean_open_N=signal,
        marks=plant.marks,activation=int(o[a[0],0])if len(a)else None,
        exposed=int(np.count_nonzero(z)),impulse=float(z.sum()*.002),min_scale=float(o[:,3].min()))
    put(p,r)
    print(now(),p.stem,r['strict'],r['reason'],round(r['peak_N'],4),r['steps'],flush=True)
    return read(p)
def main():
    global stamp
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/'registry.json';spec=plan()
    if path.exists():assert read(path)==spec
    else:put(path,spec)
    stamp=sha(path.read_bytes())
    print(now(),'locked',stamp,flush=True)
    total=[]
    with ProcessPoolExecutor(max_workers=4)as pool:
        for block in spec['blocks']:
            for i in range(0,len(block),4):
                while (HERE/'HOLD').exists() or shutil.disk_usage(HERE).free<60*2**30 or float(P('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(12)
                assert plan()==spec
                total.extend(pool.map(run,block[i:i+4]))
            score={}
            for a in total:
                g=a['job'];k=g['wave']['kind']+'_'+g['law']
                s=score.setdefault(k,[0,0,0]);s[0]+=int(a['strict']);s[1]+=1;s[2]+=int(a['exposed']>0)
            for j in NAMES:
                b=[a for a in total[-len(block):] if a['job']['root']==j]
                if b:
                    assert len({a['integration_sha']for a in b})==1
                    assert all(t['job']['wave']==b[0]['job']['wave'] and t['job']['cal']==b[0]['job']['cal']for t in b)
                    for a in b:
                        if a['activation'] is None or a['activation']>=a['job']['wave']['start']:
                            q=next(t for t in b if t['job']['law']=='fixed')
                            start=str(a['job']['wave']['start'])
                            if start in q['marks'] and (a['activation'] is None or a['activation']>int(start)):
                                assert a['marks'][start]==q['marks'][start]
            result=dict(n=len(total),steps=sum(a['steps']for a in total),table=score,at=now(),build=stamp)
            put(DEST/'progress.json',result)
    assert len(total)==164
    put(HERE/'delivery/closing.done.json',result)
if __name__=='__main__':
    with (HERE/'closing.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
