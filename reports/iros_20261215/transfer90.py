"""Paired local stress tests. No parameter search or fitting. No external torque."""
from switch90 import *
from random import Random

def trials():
    batch=[]
    for i in range(101,113):
        g=Random(7402000+i); u=lambda a,b:round(g.uniform(a,b),7)
        v=make('base',{})
        e=v['env']
        e.update(slot=i,blind_sensor_seed=5116000+i,split='local90' if i<=108 else 'friction',
            dx=round(e['dx']+u(-.004,.004),7),dy=round(e['dy']+u(-.004,.004),7),
            yaw_deg=round(e['yaw_deg']+u(-.65,.65),7),mass_scale=u(1.,1.2),
            damping_Nms=u(.44,.55),wheel_mu=u(.80,.94),finger_mu=u(.88,1.03),
            friction_Nm=u(.6728,.7928) if i<=108 else [.15,.35,.55,.95][i-109],
            delay=g.choice([0,1,2]),sigma_N=u(.04,.09),bias_N=u(-.12,.12))
        batch.extend([v,dict(v,group='sense',opts=RULE.copy())])
    return batch
def verify(stage,z):
    for a,b in zip(z[::2],z[1::2]):
        assert a['case']['env']==b['case']['env']
        assert a['initial']==b['initial'] and a['prefix']==b['prefix'] and a['opening']==b['opening']
        if not b['switch_on']:assert a['digest']==b['digest']
    check(stage,z)
if __name__=='__main__':
    with restrict():
        setup()
        for k,h in load('delivery/switch.plan.json')['sources'].items():assert sha(Path(k).read_bytes())==h
        assert load('delivery/switch.plan.json')['jobs'][0]['opts']==RULE
        j=trials()
        for stage,m in [('near',j[:16]),('friction',j[16:])]:
            v=runset(stage,m,LOG+['src/transfer90.py'])
            verify(stage,v)
