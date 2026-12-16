"""Final-arc pressure along the jaw axis at a pre-rotated wrist. Frozen controller comparison."""
from tail import *
import tail
old_init=tail.init
class Tangent(Tail):
    def _tool_pose(self,d,a,*args,**kw):
        p,R=super()._tool_pose(d,a,*args,**kw)
        if self.phase in ('open','hold','release','retreat_arm'):
            p=p+.001*(self.side*R[:,1]-self.back*R[:,2])
        return p,R
    def update(self,d,phase,frac,raw,theta):
        g=self.opts
        a=np.rad2deg(d.qpos[-1])
        fade=ramp((12.-a)/7.)*ramp(self.age/2.)
        if phase=='release':fade*=1-ramp(frac)
        if phase not in ('open','hold','release'):fade=0.
        self.side+=np.clip(fade*g['side']-self.side,-.018,.018)
        self.back+=np.clip(fade*g['back']-self.back,-.018,.018)
        return super().update(d,phase,frac,raw,theta)
def fresh(prefix,opt):
    a=old_init(prefix,opt)
    a[2].__class__=Tangent
    a[2].side=0.;a[2].back=0.
    return a
def task(args):
    with patch.object(tail,'init',fresh):return tail.worktail(args)
def launch(tag,jobs,workers=4):
    hs={k:sha(P('src',k).read_bytes()) for k in ('distal.py','tail.py','probe.py','opening.py','closing.py')}
    items=[(*a,hs) for a in jobs]
    f=P(tag+'.plan.json')
    if f.exists():assert read(f)==json.loads(encode(items))
    else:put(f,items)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(task,t)for t in items]):rows.append(future.result())
    put(P(tag+'.done.json'),dict(n=len(rows),at=now()))
    return rows
if __name__=='__main__':
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recipes=[dict(speed=1.8,lead=.40,yaw=y,pinch=p,trim=0.,brake=.65,side=s,back=b)
            for y,p,s,b in [(-25,2,2.5,0),(-25,2,1.2,0),(-25,2,-1.2,0),(-25,2,-2.5,0),
                (-25,2,3.,2.),(-25,2,2.,1.),(-25,2,-1.5,1.5),(-30,0,2.5,0),
                (-29,3,1.5,.5),(-23,3,3.6,.8)]]
        dev=['pull60_93','pull60_403']
        rows=launch('distal',[(k,'jaw%02d'%i,'return',o) for i,o in enumerate(recipes) for k in dev])
        options={}
        for i in range(len(recipes)):
            a=[r for r in rows if r['variant']=='jaw%02d'%i]
            assert len(a)==2
            options[i]=(-sum(r['strict']for r in a),-sum(r['full']for r in a),-sum(r['ready_closed']for r in a),
                        max(r['peak_N'] for r in a),sum(r['steps']for r in a),i)
        win=min(options,key=options.get)
        put(P('jawwin.json'),dict(case_order=dev,score=options,win=win))
        if options[win][1]<0:
            key='jaw%02d'%win
            jobs=[(k,key,'return',recipes[win]) for k in inputs() if k.startswith('pull') and k not in dev]
            jobs+=[(k,key+'_station','station',recipes[win]) for k in inputs() if k.startswith('pull')]
            launch('jaw_check',jobs)
