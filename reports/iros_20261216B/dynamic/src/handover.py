"""P6 release timing ablation on 15-degree push. No door label, schedule or teacher action."""
from program import trialset,PROFILES,Allocation,Random,FULL
from factor import P,read,sha,key,boot,integrity,save,ROOT,now
from preflight import verified
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import allocation,follow,guard92,engine,json,fcntl,numpy as np,time,shutil
from statistics import median
out=ROOT/'extra/handover'
policies=('original','dwell','residual')
class Handover(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.gate=c['handover']
        self.hold_start=None
        self.log_gate=[]
        self.ready_to_release=False
        self.release_at=None
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase=='hold':
            k=self.k-1
            if self.hold_start is None:
                self.hold_start=k
                self.before_hold=self.stream.hexdigest()
            if k%10==0:
                assert int(self.ctrl.log[-1][0])==k
                # Use only completed noisy/delayed windows and the last available hinge tangent.
                x=np.asarray([x[40:42] for x in self.ctrl.log[-6:]])
                ft=float(np.median(x@np.array(self._robot_t)))
                self.ready_to_release=abs(ft)<=1.25
                self.log_gate.append([k-self.hold_start,round(ft,6)])
            if self.gate=='dwell':
                permit=self.k>=self.hold_start+750
            elif self.gate=='residual':
                permit=self.ready_to_release
            else:permit=True
            # p6.run checks this *after* its own 500 Hz stability and grasp criteria.
            # A veto lasts one step, cannot override those criteria, and never lengthens a timeout.
            self.run_cfg['teacher_release_earliest_step']=0 if permit else self.k+1
        if phase=='release' and self.release_at is None:self.release_at=self.k-1
    def finalize(self,row,save_trace):
        with patch.object(engine,'ROOT',out),patch.object(follow,'ROOT',out),patch.object(guard92,'ROOT',out),patch.object(allocation,'ROOT',out):
            r=super().finalize(row,save_trace)
        r.update(handoff=dict(rule=self.gate,start=self.hold_start,release=self.release_at,
            force_trace=self.log_gate,first_hold_digest=getattr(self,'before_hold',None)))
        return r
def design():
    base=next(c for c in trialset()['joint04'] if c['env']['slot']==920 and c['group']=='joint3')
    batches=[]
    for j in range(9):
        k=1100+j if j else 920
        rng=Random(26121677+k)
        u=lambda a,b:round(rng.uniform(a,b),7)
        e=base['env']if not j else dict(slot=k,split='late_load_release_dev',mass_scale=u(.8,1.55),
            damping_Nms=u(.23,.57),friction_Nm=u(.25,.86),finger_mu=u(.83,1.14),wheel_mu=u(.79,1.17),
            dx=u(-.012,.012),dy=u(-.012,.012),yaw_deg=u(-1.5,1.5),sigma_N=u(.04,.12),delay=(j-1)%4,
            blind_sensor_seed=77110000+k,bias_N=u(-.11,.11),onset=10*rng.randint(263,338),
            ramp=10*rng.randint(7,15),duration=10*rng.randint(44,87),slow_fall=10*rng.randint(43,84),
            torque_Nm=round([1.32,1.68,2.05,2.40,1.53,2.28,1.96,2.53][j-1]+u(-.055,.055),7))
        batch=[dict(base,env=e,profile=p,handover=g,group='letgo'+g) for p in PROFILES
               for g in (policies if j else policies[1:])]
        rng.shuffle(batch);batches.append(batch)
    return batches
def execute(c):
    integrity()
    uid=key(c)
    path=out/'receipts'/(uid+'.json')
    if not path.exists():
        p6=engine.pilot.configure(ROOT/'shadow')
        actual=p6.run
        def wrapper(cfg,*a,**kw):
            driver=kw['integrator']
            assert isinstance(driver,Handover) and not kw.get('held_teacher')
            assert cfg.get('teacher_release_earliest_step',0)==0 and cfg.get('grip_hold_s',.5)==.5
            assert cfg['phase_timeout_s']['hold']==7
            driver.run_cfg=cfg
            return actual(cfg,*a,**kw)
        with patch.object(p6,'run',wrapper):
            r=engine.run(c)
        assert r['id']==uid
        r.update(case=c,build=build,completed=now())
        verified(out,r)
        save(path,r)
    r=read(path)
    assert r['case']==c and r['build']==build
    verified(out,r)
    assert sha((out/'decisions'/(uid+'.npz')).read_bytes())==r['decision_sha']
    print(now(),uid,r['pass_strict'],r['failure'],r['handoff']['release'],flush=True)
    return r
def check(groups):
    cases=[]
    for j,group in enumerate(groups):
        block={(r['profile'],r['handoff']['rule']):r for r in group}
        for p in PROFILES:
            if j==0:
                old=read(ROOT/'receipts'/f'joint3-push15-920-both-{p}-p6.json')
                verified(ROOT,old)
                block[p,'original']=old
            v=[block[p,g] for g in policies]
            a=v[0]
            for r in v:
                assert all(a[k]==r[k]for k in ('prefix','initial','opening','open_steps','contact_trace_sha','decision_sha'))
                assert dict(r['case'],group='joint3',handover=None)==dict(a['case'],group='joint3',handover=None)
                if j:assert r['handoff']['first_hold_digest']==a['handoff']['first_hold_digest']
            def hold(r):
                e=dict(r['events'])
                return round(e['hold']-e['open'],4) if 'hold'in e else None
            cases.append(dict(id=a['env'],profile=p,passed=[r['pass_strict'] for r in v],
                both=[r['pass_strict']and not r['off_fingers']for r in v],hold_s=[hold(r)for r in v],
                peaks=[r['peak_N']for r in v],last=[r['failure'] for r in v],digest_same=[a['digest']==r['digest']for r in v]))
        for g in policies:
            x=[block[p,g]for p in PROFILES[1:]]
            assert all(r['branch']==x[0]['branch']for r in x)
    table={}
    for p in ['all']+PROFILES:
        v=[r for r in cases if r['id']!=920 and (p=='all' or r['profile']==p)]
        if not v:continue
        m=[q for q in v if None not in q['hold_s']]
        table[p]=dict(n=len(v),success=[sum(q['passed'][k]for q in v)for k in range(3)],
            both=[sum(q['both'][k]for q in v)for k in range(3)],comparable_hold=len(m),
            hold_delta_s=[median(q['hold_s'][k]-q['hold_s'][0]for q in m)for k in range(3)] if m else None)
    return dict(n=sum(len(g)for g in groups),reuse=4,steps=sum(r['steps']for g in groups for r in g),
                policies=policies,table=table,cases=cases)
def run():
    global build
    boot(Handover)
    for n in ('receipts','films','snapshots','contacts','decisions'):(out/n).mkdir(parents=True,exist_ok=True)
    files=FULL+['src/handover.py']
    sources={k:sha(P(k).read_bytes()) for k in files}
    batches=design()
    build=sha(json.dumps(sources,sort_keys=True).encode())
    reg=dict(sources=sources,build=build,jobs=batches)
    p=out/'registry.json'
    if p.exists():assert read(p)==reg
    else:save(p,reg)
    print('locked',sha(p.read_bytes()),flush=True)
    allrows=[]
    with ProcessPoolExecutor(max_workers=4)as pool:
        for group in batches:
            while P('HOLD').exists() or shutil.disk_usage(ROOT).free<60*2**30 or float(P('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(10)
            allrows.append(list(pool.map(execute,group)))
            a=check(allrows)
            save(out/'progress.json',a);print(a['n'],a['table'],flush=True)
    assert a['n']==104
    save(out/'done.json',a);save('delivery/handover.checked.json',a)
if __name__=='__main__':
    with P('handover.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
