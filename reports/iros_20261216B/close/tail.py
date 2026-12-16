"""Hold wrist yaw until release, at frozen force, time and geometry limits."""
from probe import *
class Tail(c.ReturnArm):
    def _tool_pose(self,d,a,*args,**kw):
        p,R=super()._tool_pose(d,a,*args,**kw)
        if self.phase in ('open','hold','release','retreat_arm'):
            R=Rotation.from_euler('z',self.yaw_blend,degrees=True).as_matrix()@R
            p=p-self.trim*.001*R[:,2]
        return p,R
    def update(self,d,phase,frac,raw,theta):
        g=self.opts
        a=np.rad2deg(d.qpos[-1])
        active=phase in ('open','hold')
        fade=ramp((53-a)/19)*ramp(self.age/2.)
        if phase=='retreat_arm':fade*=1-ramp(frac)
        if phase not in ('open','hold','release','retreat_arm'):fade=0.
        ideal=fade*g['yaw']
        self.yaw_blend+=np.clip(ideal-self.yaw_blend,-.095,.095)
        z=1000.*(d.site_xpos[self.grasp_id]-d.site_xpos[self.handle_id])@d.site_xmat[self.grasp_id].reshape(3,3)[:,2]
        target=g.get('trim',0.)*ramp((z-1.4)/2.)*float(active)
        self.trim+=np.clip(target-self.trim,-.023,.023)
        self.cfg['closed_command_width_m']=self.w0-.001*g.get('pinch',0.)*fade
        return super().update(d,phase,frac,raw,theta)
def init(prefix,opt):
    m,d,arm,drive,cfg,gain,meter=orig(prefix)
    arm.__class__=Tail;arm.opts=opt
    arm.w0=cfg['closed_command_width_m'];arm.yaw_blend=0.;arm.trim=0.
    return m,d,arm,drive,cfg,gain,meter
def worktail(args):
    name,key,mode,opt,hashes=args
    path=OUT/(name+'_'+key+'.json')
    src=read(OUT/(name+'_open.json'))
    if path.exists():
        r=read(path);assert r['hashes']==hashes and r['opt']==opt and sha((OUT/r['array']).read_bytes())==r['array_sha']
        return r
    assert verify()==src['source_build']
    begin=time.monotonic()
    source=inspect.getsource(c.simulate)
    v="speed=opt['speed']*min(1.,elapsed/1.5)"
    assert source.count(v)==1
    source=source.replace(v,v+"*(1-opt.get('brake',0.)*ramp((2.5-theta)/2.3))")
    scope=dict(c.__dict__,restore=lambda p:init(p,opt))
    exec(compile(source,'<tail>','exec'),scope)
    r,x,y=scope['simulate'](src,mode,opt)
    npz=path.with_suffix('.npz')
    r.update(variant=key,case=name,array=npz.name,array_sha=store(npz,dense=x,film=y),
             at=now(),hashes=hashes,wall_s=time.monotonic()-begin)
    put(path,r)
    print(now(),name,key,r['full'],r['strict'],r['reason'],round(r['end_deg'],3),round(r['peak_N'],3),len(r['missing_steps']),flush=True)
    return r
def runset(tag,jobs,workers=4):
    hashes={k:sha(P('src',k).read_bytes()) for k in ('tail.py','probe.py','opening.py','closing.py')}
    items=[(*a,hashes) for a in jobs]
    f=P(tag+'.plan.json')
    if f.exists():assert read(f)==json.loads(encode(items))
    else:put(f,items)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(worktail,t)for t in items]):rows.append(future.result())
    put(P(tag+'.done.json'),dict(n=len(rows),at=now()))
    return rows
if __name__=='__main__':
    with P('close.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recipes=[dict(speed=1.8,lead=.40,yaw=y,pinch=p,trim=t,brake=b)
            for y,p,t,b in [(-18,0,0,.65),(-25,2,0,.65),(-13,2,0,.65),(-30,0,0,.65),
                (-18,3,0,0),(-24,0,1.8,.55),(-18,2,1.8,.55),(-32,3,.8,.55)]]
        dev=['pull60_93','pull60_403']
        rows=runset('tail',[(k,'tail%02d'%i,'return',o) for i,o in enumerate(recipes) for k in dev])
        options={}
        for i in range(len(recipes)):
            a=[r for r in rows if r['variant']=='tail%02d'%i]
            assert len(a)==2
            options[i]=(-sum(r['strict']for r in a),-sum(r['full']for r in a),-sum(r['ready_closed']for r in a),
                        max(r['peak_N'] for r in a),sum(r['steps']for r in a),i)
        win=min(options,key=options.get)
        put(P('tailwin.json'),dict(case_order=dev,score=options,win=win))
        if options[win][1]<0:
            key='tail%02d'%win
            jobs=[(k,key,'return',recipes[win]) for k in inputs() if k.startswith('pull') and k not in dev]
            jobs+=[(k,key+'_station','station',recipes[win]) for k in inputs() if k.startswith('pull')]
            runset('tail_check',jobs)
