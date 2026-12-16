"""Prospective first transfer of one complete admission law chosen on the old cohort.
Fixed before the new cases are executed. The same physical initialization and all four loads
are compared across four controllers. Neither teachers nor scene labels are used to choose actions.
"""
from lanes import *
from gate_motion import Gated,old
class Factory:
    def __new__(cls,c):
        return Gated(c) if 'adapt' in c else Allocation(c)
def design():
    out={}
    for j in range(8):
        prefix=getold('pull60',906,'quiet')['case']
        # Independent jitter within the range studied in roots 901-908. No copied sensor realizations.
        env=randomize(prefix,1401+j,[2.01,4.92,3.18,5.71,2.76,5.94,3.51,4.63][j],
            [1.05,1.45,1.75,2.05,1.33,1.52,2.45,2.02][j])['env']
        g=Random(81791401+j)
        env['friction_Nm']=round([.26,.74,1.04,.44,.82,1.18,.53,1.11][j]+g.uniform(-.07,.07),7)
        env['split']='after_admission_transfer'
        batch=[]
        for profile in PROFILES:
            base=getold('pull60',906,profile,'joint1')['case']
            ref=getold('pull60',906,profile,'joint3')['case']
            new=old(906,profile)
            batch.extend([dict(base,group='testFixed',env=env),dict(ref,group='testJoint',env=env),
                   dict(new,group='testHold',adapt=False,env=env),dict(new,group='testGate',env=env)])
        Random(20501600+j).shuffle(batch);out['test%02d'%j]=batch
    return out
def check(r):
    commoncheck(r)
    if r['group']=='testHold':assert r['handoff_to_allocator']is None
    if r['group']in ('testHold','testGate'):
        q=read('receipts/admit-pull60-906-both-sustain-p6.json')['case']
        assert dict(r['case'],group='admit',adapt=True,profile=q['profile'],env=q['env'])==q
if __name__=='__main__':
    assert read('delivery/admitA.verified.json')['uninterrupted']==3
    h=read('delivery/admitA.plan.json')['sources']
    for p,d in h.items():assert sha(P(p).read_bytes())==d
    lane('test',Factory,design(),['drive','progress','combined_pull','gate_motion','transfer'],5,check)
