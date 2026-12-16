"""Follow-up velocity compliance from preceding 20 ms inverse-dynamics residuals.
No torque or schedule inputs. Frozen before comparing 6 heavy and 6 no-load returns.
"""
from dynamic import *
from sense import MomentumWindow
from p90 import ramp
class Compliance:
    def __init__(self):
        self.measurement=None
        self.count=0;self.speed_scale=1.
        self.records=[]
    def after(self,m,d,v0):
        if self.measurement is None:self.measurement=MomentumWindow(m)
        self.measurement.integrate(m,d,v0)
        self.count+=1
    def scale(self,angle,ref):
        if not self.count or self.count%10:return self.speed_scale
        f=self.measurement.value()
        # +z door axis, front-side handle radius vector rotated to measured yaw.
        a=math.radians(angle)
        rx=-.095*math.cos(a)-.724*math.sin(a)
        ry=-.095*math.sin(a)+.724*math.cos(a)
        load=float((-ry*f[0]+rx*f[1])/math.hypot(rx,ry))
        lag=angle-ref
        demand=ramp((load-2.15)/1.15)*ramp((lag-.080)/.080)*ramp((angle-2.)/2.)
        # Relax rapidly when contact is increasing, recover softly when it clears.
        target=1.-.78*demand
        self.speed_scale+=np.clip(target-self.speed_scale,-.37,.070)
        self.records.append([self.count,load,lag,self.speed_scale,*f])
        return self.speed_scale
def follow(s,scope,actor):
    a='advance_plant(m,d,step,stream)'
    b='raw=max(0.,raw-DT*speed)'
    assert s.count(a)==s.count(b)==1
    s=s.replace(a,"previous_v=d.qvel.copy()\n        "+a+"\n        sense_after(m,d,previous_v)")
    s=s.replace(b,"speed*=adjust_speed(angle,theta)\n            "+b)
    scope.update(sense_after=actor.after,adjust_speed=actor.scale)
    return s,scope
def one(job):
    k,tag,level,token=job
    path=DEST/(k+'_'+tag+'.json')
    if path.exists():
        r=read(path)
        assert r['inputs_sha']==token
        if r['array']:assert sha((DEST/r['array']).read_bytes())==r['array_sha']
        return r
    pre=read(OUT/(k+'_open.json'))
    assert verify()==pre['source_build']
    opt,signal=choice(k)
    baseline=read(DEST/(k+('_heavy' if level else '_replay')+'.json'))
    ref=read(OUT/baseline['reference'])
    assert opt==ref['opt'] and pre['integration_sha']==baseline['integration_sha']
    actor=Compliance()
    plant=Plant(level)
    t=time.monotonic()
    r,x,y=make(pre,'return',opt,plant,lambda s,g:follow(s,g,actor))
    z=np.asarray(plant.torques)
    assert len(z)==len(x)==actor.count
    a=np.array(actor.records,dtype='f8').reshape(-1,7)
    assert np.isfinite(a).all() and np.array_equal(a[:,0],np.arange(10,10*(len(a)+1),10))
    assert plant.marks[0]==baseline['marks']['0']
    active=np.flatnonzero(a[:,3]<.999999)
    first=int(a[active[0],0]) if len(active) else None
    if first is None or first>START:
        assert plant.marks[START]==baseline['marks'][str(START)]
    b=DEST/baseline['array'] if baseline['array'] else OUT/ref['array']
    with np.load(b,allow_pickle=False) as old:
        if first:
            n=min(len(old['dense']),first)
            assert np.array_equal(old['dense'][:n],x[:n])
        if r['suffix_sha']==baseline['suffix_sha']:
            assert np.array_equal(old['dense'],x) and np.array_equal(old['film'],y)
    file=path.with_suffix('.npz')
    same=r['suffix_sha']==baseline['suffix_sha']
    if same:
        h=store(file,observer=a)
    else:
        h=store(file,dense=x,film=y,external_Nm=z,observer=a)
    r.update(case=k,level=level,tag=tag,mean_dynamics_X_N=signal,reference=baseline['reference'],
        baseline=baseline['tag'],same_as_reference=r['suffix_sha']==ref['suffix_sha'],array=file.name,array_sha=h,
        same_as_baseline=same,observer_only=same,first_active=first,active_n=int(len(active)),
        min_scale=float(np.min(a[:,3])),max_proxy_N=float(np.max(a[:,1])),
        inputs_sha=token,at=now(),wall_s=time.monotonic()-t,marks=plant.marks,
        max_external_Nm=float(np.max(z)),impulse_Nms=float(z.sum()*DT),survived_cut=len(z)>CUT,
        cut300=bool(len(z)>=CUT+150 and x[CUT+149,0]==0))
    put(path,r)
    print(now(),k,tag,r['full'],r['strict'],r['reason'],round(r['end_deg'],3),round(r['peak_N'],3),
          r['steps'],first,same,flush=True)
    return r
def main():
    assert read(DEST/'done.json')['n']==24
    plan=dict(inputs=sha((DEST/'plan.json').read_bytes()),sha=sha(P(__file__).read_bytes()),keys=NAMES,
        observer_columns='completed_steps tangential_N lag_deg reference_rate_scale est_X_N est_Y_N est_Z_N',
        cases={'soften_heavy':2.4,'soften_zero':0.},clock='20ms causal from prior 10 completed MuJoCo steps')
    path=DEST/'soften.plan.json'
    if path.exists():assert read(path)==plan
    else:put(path,plan)
    token=sha(path.read_bytes())
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag,level in plan['cases'].items():
            order=[NAMES[-2],NAMES[-1],*NAMES[:-2]]
            rows=[f.result()for f in as_completed([pool.submit(one,(k,tag,level,token))for k in order])]
            put(DEST/(tag+'.verified.json'),dict(n=len(rows),full=sum(r['full']for r in rows),
                strict=sum(r['strict']for r in rows),reached=sum(r['survived_cut']for r in rows),at=now()))
    put(DEST/'soften.done.json',dict(n=12,at=now()))
if __name__=='__main__':
    import math
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
