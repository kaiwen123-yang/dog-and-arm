"""Prospective paired evaluation of a rule specified before the first new draw.
The perturbation box is local, not a guarantee for arbitrary loads.
"""
from combine92 import *
from random import Random
LOCAL=COMBINED+['src/local92.py']
def paired():
    pairs=[]
    for i in range(301,313):
        raw=92 if i<307 else 93
        g=Random(14120000+i)
        j=task('previous',raw)
        e=dict(j['env'])
        def perturb(key,b):e[key]=round(e[key]+g.uniform(-b,b),7)
        for key,b in [('dx',.003),('dy',.003),('yaw_deg',.55),('mass_scale',.065),
                      ('damping_Nms',.035),('finger_mu',.04),('wheel_mu',.05),('friction_Nm',.03)]:
            perturb(key,b)
        e.update(slot=i,blind_sensor_seed=8231000+i,delay=g.choice([0,1,2,3]),sigma_N=round(g.uniform(.03,.12),7),
                 bias_N=round(g.uniform(-.12,.12),7),split='jitter'+str(raw))
        pairs.extend([dict(j,env=e),dict(entry(raw,group='proposed'),env=e)])
    return pairs
def validate_pairs(rows):
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['case']['env']==b['case']['env']
        assert a['initial']==b['initial'] and a['opening']==b['opening'] and a['prefix']==b['prefix']
def prior90():
    return [dict(entry(90,group='previous90'),env=e['env']) for e in independent()[1::2]]
def verify90(records):
    for r in records:
        b=load(REF/'receipts'/(r['id'].replace('previous90-','final-')+'.json'))
        assert b['initial']==r['initial'] and b['prefix']==r['prefix'] and b['opening']==r['opening']
if __name__=='__main__':
    with restrict():
        boot(Release)
        for k,h in load('delivery/unified.plan.json')['sources'].items():
            assert sha(Path(k).read_bytes())==h
        p=paired();q=prior90()
        reg=dict(paired=p,prior90=q)
        dest=Path('delivery/frozen-local.json')
        if dest.exists():assert load(dest)==reg
        else:save(dest,reg)
        records=compare('local',p,['src/local92.py'])
        validate_pairs(records)
        rec=compare('prior90',q,['src/local92.py'])
        verify90(rec)
        save('delivery/validated.json',dict(time=now(),new_pairs=12,regression=12))
