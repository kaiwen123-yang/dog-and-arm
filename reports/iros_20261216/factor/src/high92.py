"""Paired fixed-rule trials in an isolated D54 root. All changes after grasp."""
from confirm90 import *
import wrist90
import numpy as np,math
REF=ROOT.parent/'iros-pull90-20261215'
SOURCES=INPUTS+['src/high92.py']
def precheck():
    assert ROOT==Path('/root/autodl-tmp/iros-high-20261215')
    assert (ROOT.parent/'iros-fit-20261215/HOLD').is_file() and (REF/'HOLD').is_file()
    for line in Path('sources.sha256').read_text().splitlines():
        h,p=line.split(None,1)
        assert sha((Path('shadow')/p).read_bytes())==h,p
    for k,h in load(REF/'delivery/repeat.plan.json')['sources'].items():
        if k=='src/fixed.sh':
            assert sha((REF/k).read_bytes())==h
            assert Path(k).read_bytes()==(REF/k).read_bytes().replace(b'iros-pull90-20261215',b'iros-high-20261215')
        else:assert sha(Path(k).read_bytes())==h,k
class Move(Reserve):
    def __init__(self,c):
        super().__init__(c)
        self.path=c.get('path',{})
        self.w=0.;self.turn=0.;self.distance=0.;self.origin=None
        self.goal_s=0.;self.feed=0.
    def goal(self,phase,xy,yaw,theta,goal):
        moved=super().goal(phase,xy,yaw,theta,goal)
        if not self.path or not self.rolling:return moved
        p=self.path;u=self.last_u
        u=u+(1-u)*p.get('first',0.)*ramp(self.tm/p.get('rise',7.))
        length=p.get('length',-.060)
        # Bounded curvature. Return orientation before normal retreat.
        a=math.radians(p.get('yaw',0.))*ramp(self.tm/7.)*(1-ramp((theta-22.)/26.))
        if self.origin is None:self.origin=xy.copy()
        inc=length*(u-self.goal_s)
        self.goal_s=u
        self.origin+=inc*np.array([math.cos(yaw+a),math.sin(yaw+a)])
        self.feed+=.04*(inc/.002-self.feed);self.vff=self.feed
        self.w+=.04*((a-self.turn)/.002-self.w);self.turn=a
        self.refpoint=length*u
        return self.origin.copy()
    def wheels(self,drive,d,state,target,yaw):
        if not self.path:return super().wheels(drive,d,state,target,yaw)
        from p6_base import wheel_rates,wheel_geometry,signed_angle
        u=yaw+self.turn
        axis=np.array([math.cos(u),math.sin(u)])
        error=float(axis@(target-state['xy']))
        v=np.clip(self.feed+2.*error,-.012,.012)
        self.last_v+=float(np.clip(v-self.last_v,-.00008,.00008))
        turn=float(np.clip(self.w+1.8*signed_angle(u-state['yaw'])-.25*state['yaw_rate'],-.035,.035))
        sign,y=wheel_geometry(d,drive.body,drive.wheel_joints)
        return wheel_rates(sign,y,drive.radius,self.last_v,turn)
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        o=self.opt
        if not o or phase!='open':return p,R
        gain=ramp((self.tm-self.gate_time)/o.get('rtime',2.8))*(1-ramp((a-12)/19))
        if o.get('bias'):
            R=Rotation.from_euler('z',gain*o['bias'],degrees=True).as_matrix()@R
        if o.get('cross'):p=p+gain*o['cross']*.001*R[:,1]
        return p,R
def boot(cls=Move):
    wrist90.guard=precheck
    setup(cls)
def parent_case(i):
    g='repeat' if i<100 else ('retake' if i>=109 else 'sense')
    path=REF/'receipts'/(g+f'-pull60-{i}-'+('nominal' if i==40 else 'both')+'-quiet-p6.json')
    return load(path)
def task(name,i,updates=None,path=None):
    c=parent_case(i)['case'].copy()
    c.update(group=name,opts=dict(FINAL,**(updates or {})),path=path or {})
    return c
def test(name,jobs,extra=()):
    z=runset(name,jobs,SOURCES+list(extra))
    check(name,z)
    for r in z:
        if r['env'] in (40,90,91,92,93,111,112) and r['task']=='pull60':
            b=parent_case(r['env'])
            assert r['initial']==b['initial'] and r['opening']==b['opening'] and r['prefix']==b['prefix']
            if r['group']=='orig':assert all(r[k]==b[k] for k in ('digest','trace_sha','physical_sha','failure','steps'))
    save('delivery/'+name+'.ok.json',dict(at=now(),passed=sum(x['pass_strict'] for x in z),n=len(z)))
    return z
if __name__=='__main__':
    with restrict():
        boot()
        def block(n,opts):
            return test(n,[task(k,i,x,p) for k,x,p in opts for i in [92,93]])
        block('geometry',[('orig',{},{}),('back',{},dict(length=-.110,first=.33)),('turn',{},dict(first=.33,length=-.110,yaw=-4))])
        block('grip',[('firm',dict(pinch=5.5),{}),('orient',dict(bias=5.),{}),('orient2',dict(bias=8.,pinch=4.5),{}),
                      ('axis',dict(sync=2.,cap=14.,pinch=4.5),{}),('press',dict(bias=6.,cross=1.2,pinch=4.),{}),
                      ('releaseY',dict(bias=6.,cross=-1.2,pinch=4.),{})])

