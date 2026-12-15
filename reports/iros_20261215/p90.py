"""Deterministic same-grasp trials. Inherits P6 criteria and follow.py path tracking."""
import numpy as np, math,os,sys
from pathlib import Path
import engine, follow
from pool54 import ROOT,now,runset,restrict,save,load,job,sha
from unittest.mock import patch
from scipy.spatial.transform import Rotation
OLD=ROOT.parent/'iros-follow-20261215'
FILES=['src/follow.py','src/p90.py','src/fixed.sh','shadow/scripts/p6_single_door.py']
def ramp(x):
    x=max(0.,min(1.,x))
    return x**3*(10-15*x+6*x*x)
def make(group,settings,i=90,task='pull60',domain='both',profile='quiet'):
    t=dict(job(i,profile,'p6',domain,task,group),wheels=True,posture=True,length=.035 if task.startswith('push') else -.060)
    t.update(opts=dict(settings))
    return t
class Trial(follow.Tracking):
    def __init__(self,c):
        super().__init__(c)
        global current
        current=self
        self.opt=c['opts'] if c['task']=='pull60' else {}
        self.old_u=0.;self.acc=0.;self.tm=0.;self.g=0.;self.ref=[]
    def goal(self,phase,xy,yaw,theta,goal):
        o=self.opt
        moved=super().goal(phase,xy,yaw,theta,goal)
        if self.prefix is not None and phase in ('open','hold','release','retreat_arm','post_release_hold','stow'):
            self.tm=0 if self.start is None else (self.k-self.start)*.002
            self.g=ramp(self.tm/.6)
            if self.rolling and o.get('early'):
                # Only wheel timing changes. Leg bump and arm target remain indexed by nominal progress.
                l=self.c['length']
                u=(1-o['early'])*self.last_u+o['early']*ramp(self.tm/6.)
                self.acc+=.04*(l*(u-self.old_u)/.002-self.acc)
                self.old_u=u
                self.vff=self.acc
                self.refpoint=l*u
                return xy+self.refpoint*np.array([math.cos(yaw),math.sin(yaw)])
        return moved
    def tweak(self,phase,p,R,a):
        if not self.opt or phase not in ('open','hold','release','retreat_arm'):return p,R
        o=self.opt
        fade=1. if phase in ('open','hold') else 0.
        if phase=='release':
            if not hasattr(self,'released'):self.released=self.tm
            fade=1-ramp((self.tm-self.released)/1.5)
        gain=self.g*fade
        # Nominal tool +Z points at the bar. Yaw about the tool centre in the world frame.
        p=p+gain*.001*(o.get('depth',0.)*R[:,2]+o.get('side',0.)*R[:,1])
        turn=gain*(o.get('yaw',0.)*ramp(self.tm/2)+o.get('ratio',0.)*min(a,18.))
        if turn:R=Rotation.from_euler('z',turn,degrees=True).as_matrix()@R
        return p,R
def install(cls=Trial):
    follow.install()
    engine.Driver=cls
    p6=engine.pilot.configure(ROOT/'shadow')
    base=p6.Arm
    class Arm(base):
        def _tool_pose(self,data,angle_deg,*a,**kw):
            p,R=super()._tool_pose(data,angle_deg,*a,**kw)
            return current.tweak(self.phase,p,R,angle_deg)
        def update(self,data,phase,*a,**kw):
            if phase in ('open','hold') and current.opt.get('pinch'):
                self.cfg['closed_command_width_m']=.010-.001*current.g*current.opt['pinch']
            return super().update(data,phase,*a,**kw)
    p6.Arm=Arm

def guard():
    assert ROOT==Path('/root/autodl-tmp/iros-pull90-20261215')
    assert (ROOT.parent/'iros-fit-20261215/HOLD').exists()
    for line in Path('sources.sha256').read_text().splitlines():
        h,p=line.split(None,1)
        assert sha((Path('shadow')/p).read_bytes())==h,p
    for f,h in load(OLD/'delivery/move.plan.json')['sources'].items():
        assert sha(Path(f).read_bytes())==h,f
def check(stage,rows):
    summary={}
    for r in rows:
        source=OLD/'receipts'/('move-'+r['id'].split('-',1)[-1]+'.json')
        if source.exists():
            b=load(source)
            assert all(r[k]==b[k] for k in ('initial','prefix','opening')),r['id']
            if not r['case']['opts']:
                assert all(r[k]==b[k] for k in ('digest','trace_sha','physical_sha','steps','failure')),r['id']
        summary[r['id']]=[r['pass_strict'],r['failure'],r['door_deg'],r['tcp_mm'],r['peak_N'],r['steps']]
    save('delivery/'+stage+'.checked.json',dict(at=now(),summary=summary))
if __name__=='__main__':
    with restrict():
        guard();install()
        lanes={'old':{},'early':dict(early=.42),'pinch':dict(pinch=4),
               'turnin':dict(yaw=12),'turnout':dict(yaw=-12),'deeper':dict(depth=1.2),
               'sideplus':dict(side=1.5),'sideminus':dict(side=-1.5),
               'followbar':dict(ratio=1.),'openwrist':dict(ratio=-1.),
               'gripback':dict(pinch=4,early=.42),'preload':dict(pinch=4,yaw=12,early=.42)}
        rows=runset('screen',[make(k,o) for k,o in lanes.items()],FILES)
        check('screen',rows)
