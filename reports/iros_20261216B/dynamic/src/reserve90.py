"""Limited late pull adjustment. Uses causal progress of the existing P6 effective reference.
Keeps the force, TCP, support and timer criteria unchanged. No future load inputs.
"""
from transfer90 import *
RECORD=LOG+['src/transfer90.py','src/reserve90.py']
class Reserve(Switch):
    rate=0.;prev_a=None;extra=0.;max_extra=0.
    def goal(self,phase,xy,yaw,theta,goal):
        moved=super().goal(phase,xy,yaw,theta,goal)
        if self.prev_a is not None:
            self.rate+=.02*((theta-self.prev_a)/.002-self.rate)
        self.prev_a=theta
        e=0.
        if phase=='open' and self.decision:
            window=ramp((theta-30.)/7.)*(1-ramp((theta-48.)/8.))
            e=self.opt.get('extra',0.)*window*ramp((1.6-self.rate)/1.4)
        self.extra+=max(-.004,min(.004,e-self.extra))
        self.max_extra=max(self.max_extra,self.extra)
        return moved
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if self.extra>0.:
            # Additional mm along the handle tangent. Apply slowly at the arm update rate.
            z=p[:2]-[1.5,-.425]
            tangent=np.array([-z[1],z[0],0.])/np.linalg.norm(z)
            p=p+.001*self.extra*tangent
        return p,R
    def finalize(self,row,flag):
        r=super().finalize(row,flag);r.update(peak_extra_mm=self.max_extra)
        return r
def case(group,i,o):
    if i<=93:return make(group,o,i,domain='nominal' if i==40 else 'both')
    return dict(trials()[(i-101)*2],group=group,opts=o)
def paircheck(name,v):
    for a in v:
        i=a['env'];base='sense' if i>=101 else 'switch'
        b=load('receipts/'+base+'-'+a['id'].split('-',1)[-1]+'.json')
        assert a['initial']==b['initial'] and a['prefix']==b['prefix']
    check(name,v)
if __name__=='__main__':
    with restrict():
        setup(Reserve)
        for name,length in [('small',.35),('medium',.60)]:
            cases=[case(name,i,dict(RULE,extra=length)) for i in (102,103,105,106,90,104)]
            rs=runset(name,cases,RECORD);paircheck(name,rs)
