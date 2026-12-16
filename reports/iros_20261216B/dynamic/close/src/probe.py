"""Matched post-grasp interventions from a fixed snapshot. No threshold changes."""
import closing as c
from opening import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.spatial.transform import Rotation
from p90 import ramp
orig=c.restore
class Probe(c.ReturnArm):
    def _tool_pose(self,d,a,*args,**kw):
        p,R=super()._tool_pose(d,a,*args,**kw)
        if self.phase not in ('open','hold','release'):return p,R
        p=p-.001*self.withdraw*R[:,2]
        R=Rotation.from_euler('z',self.yaw_adjust,degrees=True).as_matrix()@R
        return p,R
    def update(self,d,phase,frac,raw,theta):
        g=self.opts
        a=np.rad2deg(d.qpos[-1])
        on=phase in ('open','hold')
        fade=ramp((53-a)/19)*ramp(self.age/2.) if on else 0.
        self.yaw_adjust=g.get('yaw',0.)*min(a,18.)/18.*fade
        z=1000.*(d.site_xpos[self.grasp_id]-d.site_xpos[self.handle_id])@d.site_xmat[self.grasp_id].reshape(3,3)[:,2]
        if on and g.get('renew') and self.pulse is None and z>=2.45 and theta>1. and self.count<14:
            self.count+=1
            self.pulse=self.age
        self.withdraw=0.;relax=0.
        if self.pulse is not None:
            t=self.age-self.pulse
            self.withdraw=3.5*ramp(t/.45)*(1-ramp((t-.62)/.45))
            relax=2.3*ramp((t-.03)/.45)*(1-ramp((t-.52)/.34))
            if t>1.32:self.pulse=None
        self.cfg['closed_command_width_m']=self.w0+(.001*(relax-g.get('pinch',0.)*fade*ramp(a/3.)))
        return super().update(d,phase,frac,raw,theta)
def entry(prefix,opt):
    m,d,arm,drive,cfg,gain,meter=orig(prefix)
    if cfg['stage']=='push':
        cfg['retreat_distance_m']=opt.get('retreat',.1)
    arm.__class__=Probe
    arm.opts=opt;arm.w0=cfg['closed_command_width_m'];arm.pulse=None;arm.count=0
    return m,d,arm,drive,cfg,gain,meter
def work(item):
    case,key,mode,opt,hashes=item
    p=OUT/(case+'_'+key+'.json')
    prefix=read(OUT/(case+'_open.json'))
    if p.exists():
        row=read(p)
        assert row['hashes']==hashes and sha((OUT/row['array']).read_bytes())==row['array_sha']
        return row
    assert verify()==prefix['source_build']
    start=time.monotonic()
    with patch.object(c,'restore',lambda x:entry(x,opt)):
        row,x,y=c.simulate(prefix,mode,opt)
    npz=p.with_suffix('.npz')
    row.update(case=case,variant=key,array=npz.name,array_sha=store(npz,dense=x,film=y),
               at=now(),hashes=hashes,wall_s=time.monotonic()-start)
    put(p,row)
    print(now(),case,key,row['full'],row['strict'],row['reason'],round(row['end_deg'],3),
          round(row['peak_N'],3),len(row['missing_steps']),flush=True)
    return row
def queue(label,jobs,workers=4):
    hashes={n:sha(P('src',n).read_bytes()) for n in ('opening.py','closing.py','probe.py')}
    tasks=[(*t,hashes) for t in jobs]
    f=P(label+'.plan.json')
    if f.exists():assert read(f)==json.loads(encode(tasks))
    else:put(f,tasks)
    result=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(work,t) for t in tasks]):
            result.append(fut.result())
    put(P(label+'.done.json'),dict(count=len(result),at=now()))
    return result
if __name__=='__main__':
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        base=dict(speed=1.8,lead=.4)
        recipes=[dict(pinch=3),dict(renew=1),dict(yaw=20),dict(yaw=-18),
             dict(pinch=3,yaw=20),dict(pinch=3,yaw=-18),dict(renew=1,pinch=2,yaw=20),
             dict(renew=1,pinch=2,yaw=-18),dict(renew=1,lead=.48),dict(pinch=4,lead=.52)]
        dev=[('pull60_'+k,'probe%02d'%i,'return',dict(base,**o)) for i,o in enumerate(recipes) for k in ['93','403']]
        repairs=[('push%d_40'%i,'clear_'+mode,mode,dict(base,retreat=.100))
                 for i in (25,15) for mode in ('return','free','station')]
        results=queue('screen',dev[:4]+repairs+dev[4:])
        options={}
        for k in range(len(recipes)):
            chosen=[r for r in results if r['variant']=='probe%02d'%k]
            assert len(chosen)==2
            options[k]=(-sum(r['strict'] for r in chosen),-sum(r['full'] for r in chosen),
                        -sum(r['ready_closed'] for r in chosen),sum(r['end_deg'] for r in chosen),k)
        win=min(options,key=options.get)
        put(P('selected.json'),dict(criteria=options,winner=win))
        if options[win][1]<0:
            key='probe%02d'%win
            fixed=dict(base,**recipes[win])
            jobs=[(name,key,'return',fixed) for name in inputs() if name.startswith('pull') and name not in ('pull60_93','pull60_403')]
            jobs+=[(name,key+'_station','station',fixed) for name in inputs() if name.startswith('pull')]
            queue('response',jobs)
