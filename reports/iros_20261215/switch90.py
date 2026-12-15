"""A single causal branch decision. No trained model or access to environment parameters."""
from wrist90 import *
from verify90 import POLICY
LOG=EXT+['src/verify90.py','src/switch90.py']
RULE=dict(POLICY,early=0.,switch=.95)
class Switch(Wrist):
    def __init__(self,c):
        super().__init__(c)
        self.recipe=self.opt.copy()
        self.opt={};self.score=None;self.decision=None;self.gate_time=None
    def goal(self,phase,xy,yaw,theta,goal):
        if self.recipe and phase=='open' and self.decision is None and len(self.ctrl.log)>=20:
            # Completed 20 ms observations only. col 40 is the noisy/delayed
            # model-based force in +X, the nominal closing direction at entry.
            self.score=float(np.mean([x[40] for x in self.ctrl.log[6:20]]))
            self.decision=self.score>=self.recipe['switch']
            self.gate_time=self.tm
            if self.decision:
                self.opt=self.recipe.copy()
                self.opt.pop('early',None)
        move=super().goal(phase,xy,yaw,theta,goal)
        if self.decision:
            self.g=ramp((self.tm-self.gate_time)/self.opt.get('rise',.55))
            if self.opt.get('gripfade'):self.g*=1-ramp((theta-32.)/20.)
        return move
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r.update(observed_X_N=self.score,switch_on=self.decision,switch_time=self.gate_time)
        return r
def setup(cls=Switch):
    init(cls)
    p6=engine.pilot.configure(ROOT/'shadow')
    parent=p6.Arm
    class Adjust(parent):
        def update(self,data,phase,*args,**kw):
            o=p90.current.opt
            if phase=='open' and o:
                self.cfg['angle_rate_deg_s']=1.8+(o['speed']-1.8)*ramp((p90.current.tm-p90.current.gate_time)/.60)
            return super().update(data,phase,*args,**kw)
    p6.Arm=Adjust
def matrix(name,rule):
    return [make(name,rule,i,t,d) for i,t,d in [(90,'pull60','both'),(40,'pull60','nominal'),
        (91,'pull60','both'),(40,'push25','nominal'),(92,'pull60','both'),(93,'pull60','both')]]
if __name__=='__main__':
    with restrict():
        setup()
        z=runset('switch',matrix('switch',RULE),LOG)
        check('switch',z)
        for r in z:
            if r['switch_on'] or r['env'] in [92,93]:continue
            old=load(OLD/'receipts'/('move-'+r['id'].split('-',1)[1]+'.json'))
            assert all(r[k]==old[k] for k in ('digest','trace_sha','physical_sha'))
        print('no-op verified',flush=True)
        candidates=[dict(RULE,pinch=u,sync=v,speed=w,cap=t) for u,v,w,t in
          [(4,1.6,3.6,17),(3,1.2,3.0,21),(4,1.7,4.2,18),(3,1.4,3.6,17)]]
        jobs=[make('range'+str(k),o,i) for k,o in enumerate(candidates) for i in [90,92,93]]
        rows=runset('range',jobs,LOG);check('range',rows)
