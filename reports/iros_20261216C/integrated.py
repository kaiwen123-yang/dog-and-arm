"""Isolate planar compliance, servo interpolation and release veto in one uninterrupted P6 run."""
from lanes import *
import engine,handover,surge
from substep import Smooth
from handover import Handover
from admittance import YieldXY
class Combined(Smooth,Handover):
    def step(self,m,d):
        if self.c['interpolate']:super().step(m,d)
        else:YieldXY.step(self,m,d)
def install():
    surge.OUT=handover.out=ROOT
    p6=engine.pilot.configure(ROOT/'shadow')
    original=p6.run
    def run(cfg,*args,**kwargs):
        d=kwargs['integrator']
        assert isinstance(d,Combined) and not kwargs.get('held_teacher') and not cfg.get('teacher_release_earliest_step',0)
        assert cfg['phase_timeout_s']['hold']==7 and cfg.get('grip_hold_s',.5)==.5
        d.run_cfg=cfg
        return original(cfg,*args,**kwargs)
    p6.run=run
def treatment(c,g):
    # Full 2x2 with the smooth XY module plus an unsmoothed XY ablation.
    gain=g in (1,2,4)
    return dict(c,group='mix'+str(g),generation='guarded',hand='depth',body='whole',
        wheels=True,posture=True,surge='xy',handover='residual'if g in (3,4)else 'original',
        response=[0.,.62,.85,.025] if gain else [0.,0.,0.,.05],interpolate=g in (2,4))
def design():
    panels={}
    def ref(i,p):return read(BASE/'extra/substep/receipts'/f'smooth-push25-{i}-both-{p}-p6.json')['case']
    panels['mixpin']=[treatment(ref(i,'reverse'),g) for i in [1002,1007] for g in [0,1,2]]
    panels['mixold']=[treatment(ref(i,p),4)for i in range(1001,1009)for p in PROFILES]
    for i in range(8):
        jobs=[]
        for t,slot,parent_i in [('push15',1301+i,920),('push25',1311+i,915)]:
            onset=([5.8,6.25,5.2,6.67,5.69,6.41,6.2,6.53]if t=='push15'else[3.6,9.85,5.2,10.42,3.45,11.15,5.05,10.77])[i]
            c=randomize(getold(t,parent_i,'quiet')['case'],slot,onset,[1.45,1.91,2.34,2.56,1.61,2.19,2.65,2.31][i])
            jobs+=[treatment(dict(c,profile=p),g)for p in PROFILES for g in range(5)]
        Random(612161055+i).shuffle(jobs);panels['mix%02d'%i]=jobs
    return panels
def check(r):
    commoncheck(r)
    c=r['case']
    if r['env']<1100:
        k=int(r['group'][-1])
        sub,label=('substep','smooth') if k in [2,4] else ('xy_panel','fixedgain4' if k==1 else 'fixedgain0')
        a=read(BASE/'extra'/sub/'receipts'/(r['id'].replace(r['group'],label)+'.json'))
        fields=['prefix','initial','opening','contact_trace_sha','decision_sha','open_steps']
        if k!=4:fields+=['digest','physical_sha','trace_sha','steps','failure','pass_strict']
        assert all(a[x]==r[x]for x in fields),r['id']
    assert r['handoff']['rule']==c['handover']
if __name__=='__main__':
    lane('mix',Combined,design(),['compliant','surge','admittance','xy_panel','substep','handover','integrated'],5,check,install)
